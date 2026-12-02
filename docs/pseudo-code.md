## Đầu vào: 
* Tập các bộ ba huấn luyện dương T = {(h, r, t)}
* Mô hình KGE f_model (TransE, RotatE, MuRP...) với hàm mã hóa truy vấn (query_encoder) và mục tiêu (target_encoder)
* Các siêu tham số KGAU: align_alpha, uniform_t, uniform_gamma_q, uniform_gamma_y, uniform_gamma_e
* Các siêu tham số KGAU mở rộng: align_margin (với KGmAULoss/KGmAmULoss), uniform_margin (với KGmAmULoss)

## Quá trình huấn luyện (cho mỗi batch dương B từ T):
1. Trích xuất batch các bộ ba dương (h, r, t) thuộc B.
2. Với mỗi bộ ba (h, r, t) trong B:
    * a. Tính toán biểu diễn truy vấn: query_e = f_model.query_encoder(h, r, t)
    * b. Tính toán biểu diễn mục tiêu: target_e = f_model.target_encoder(h, r, t)
    * c. L2-Chuẩn hóa: x = L2_normalize(query_e), y = L2_normalize(target_e)
    
3. Tính Alignment Loss (L_align):
    * Tính khoảng cách giữa cặp (x, y). 
    * Ví dụ với chuẩn KGAU: L_align = avg(||x - y||^align_alpha)
        
4. Tính Uniformity Loss (L_uniform):
    * a. Trích xuất các tập nhúng cần phân bố đều dựa trên các uniform_gamma. Các tập có thể bao gồm:
        * Tập các truy vấn query_e (nếu uniform_gamma_q > 0)
        * Tập các mục tiêu target_e (nếu uniform_gamma_y > 0)
        * Tập các thực thể h, t (nếu uniform_gamma_e > 0)
    * b. Với mỗi tập nhúng E đang xét, chuẩn hóa L2 và tính:

        L_uniform_E = log( mean_{i<j} exp(-uniform_t * ||E_i - E_j||^2) )

    * c. Tính Uniformity Loss tổng:

        L_uniform = uniform_gamma_q * L_uniform_Q
                 + uniform_gamma_y * L_uniform_Y
                 + uniform_gamma_e * L_uniform_E
        
5. Tính KGAU Loss tổng:

    L_total = L_align + L_uniform + Regularization_Loss (nếu có)
        
6. Cập nhật tham số mô hình thông qua gradient descent với L_total.

## Nguồn:
* strategy.py
* loss.py