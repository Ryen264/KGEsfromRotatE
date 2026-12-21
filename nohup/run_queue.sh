#!/bin/bash
# Danh sách các file config chạy tuần tự (dùng # để tạm bỏ qua config chưa muốn chạy)
CONFIGS=(
    # --- P0: Bắt buộc chạy trước (gom nhiều fix lớn nhất + đo lại tốc độ/VRAM) ---
    "configs/MuRP128_WN18RR_kgau_qs_200e.json"
    "configs/AttH128_WN18RR_kgau_qs_200e.json"
    "configs/MuRP128_FB15k237_kgau_qs_200e.json"

    # --- P1: Kiểm chứng các model đổi logic không gian / khoảng cách / bias ---
    "configs/MuRE128_WN18RR_kgau_qs_200e.json"
    "configs/MuRE128_WN18RR_sans_200e.json"
    "configs/RotatE128_WN18RR_sans_200e.json"
    "configs/MuRP128_WN18RR_sans_200e.json"
    "configs/AttH128_WN18RR_sans_200e.json"

    # --- P2: Regression check fix log_q=0 & mở rộng sang FB15k-237 ---
    #"configs/ComplEx128_WN18RR_kgau_qs_200e.json"
    #"configs/AttH128_FB15k237_kgau_qs_200e.json"
    #"configs/MuRE128_FB15k237_kgau_qs_200e.json"
    #"configs/ComplEx128_FB15k237_kgau_qs_200e.json"

    # --- P3: Chạy thêm nếu đưa vào bảng thực nghiệm chính ---
    #"configs/TransERR128_WN18RR_kgau_qs_200e.json"
    #"configs/pRotatE128_WN18RR_kgau_qs_200e.json"
    #"configs/MuRP128_WN18RR_kgau_100e.json"
    #"configs/AttH128_WN18RR_kgau_100e.json"
    #"configs/MuRE128_WN18RR_kgau_100e.json"
    #"configs/TransE128_WN18RR_kgau_qs_200e.json"
)


main() {
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NOHUP_DIR="$ROOT/nohup"
LOG_DIR="$NOHUP_DIR/logs"
PID_FILE="$NOHUP_DIR/job.pid"
META_FILE="$NOHUP_DIR/job.meta"
LATEST_LINK="$LOG_DIR/latest.log"

mkdir -p "$LOG_DIR"

# Kiểm tra tránh chạy trùng nếu đang có job khác hoạt động
if [ -f "$PID_FILE" ]; then
    OLD_PID="$(cat "$PID_FILE")"
    if kill -0 "$OLD_PID" 2>/dev/null; then
        echo "Job already running (pid $OLD_PID). Stop it first: ./nohup/stop.sh"
        exit 1
    fi
    rm -f "$PID_FILE" "$META_FILE"
fi

# Kích hoạt môi trường ảo .venv của project (giống run.sh)
if [ -f "$ROOT/.venv/bin/activate" ]; then
    . "$ROOT/.venv/bin/activate"
fi

PYTHON="python3"
if [ -x "$ROOT/.venv/bin/python" ]; then
    PYTHON="$ROOT/.venv/bin/python"
fi

cd "$ROOT" || exit 1

# Lưu PID của tiến trình queue và dọn dẹp PID/tiến trình con khi dừng
CHILD_PID=""
cleanup() {
    if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill "$CHILD_PID" 2>/dev/null
    fi
    rm -f "$PID_FILE" "$META_FILE"
}
trap cleanup EXIT INT TERM

echo "$$" > "$PID_FILE"

echo "=== Bắt đầu chuỗi thực nghiệm lúc: $(date '+%Y-%m-%d %H:%M:%S') ==="
echo "Queue PID: $$ | Python: $PYTHON ($($PYTHON --version 2>&1))"

TOTAL=${#CONFIGS[@]}
INDEX=0

for CONFIG in "${CONFIGS[@]}"; do
    INDEX=$((INDEX + 1))
    echo ""
    echo "----------------------------------------------------------------"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ($INDEX/$TOTAL) Đang chạy: $CONFIG"
    echo "----------------------------------------------------------------"

    if [ ! -f "$ROOT/$CONFIG" ] && [ ! -f "$CONFIG" ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] BỎ QUA (không tìm thấy file): $CONFIG"
        continue
    fi

    CONFIG_STEM="$(basename "$CONFIG" .json)"
    TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
    LOG_FILE="$LOG_DIR/${CONFIG_STEM}_${TIMESTAMP}.log"
    CMD="$PYTHON -u main.py $CONFIG"

    {
        echo "pid=$$"
        echo "queue_step=$INDEX/$TOTAL"
        echo "started=$(date -Iseconds 2>/dev/null || date)"
        echo "config=$CONFIG"
        echo "log=$LOG_FILE"
        echo "cmd=$CMD"
    } > "$META_FILE"

    ln -sf "$(basename "$LOG_FILE")" "$LATEST_LINK"
    echo "Log file: $LOG_FILE"

    # Chạy tuần tự từng model và ghi đồng thời ra log riêng của model lẫn log tổng
    "$PYTHON" -u main.py "$CONFIG" >> "$LOG_FILE" 2>&1 &
    CHILD_PID=$!
    wait "$CHILD_PID"
    EXIT_CODE=$?
    CHILD_PID=""

    if [ $EXIT_CODE -eq 0 ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ($INDEX/$TOTAL) HOÀN THÀNH: $CONFIG"
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ($INDEX/$TOTAL) LỖI (code=$EXIT_CODE): $CONFIG — chuyển sang config tiếp theo..."
    fi
done

echo ""
echo "=== Kết thúc toàn bộ chuỗi thực nghiệm lúc: $(date '+%Y-%m-%d %H:%M:%S') ==="
}

main "$@"