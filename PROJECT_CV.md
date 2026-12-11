# TrueTissue – Ghi chú dự án cho CV

> Hệ thống AI **nhuộm màu ảo (virtual H&E staining)** ảnh mô bệnh học: biến ảnh mô xám thành ảnh nhuộm H&E bằng **GAN (Pix2Pix, UNet + PatchGAN)**, sau đó **phân loại Normal/Tumor bằng ResNet-18** và **khoanh vùng nghi ngờ bằng Grad-CAM**. Có 2 giao diện: **Flask** (REST API + JS) và **Streamlit** (đã deploy: https://truetissue.streamlit.app/). Train hoàn toàn trên **laptop CPU, 8 GB RAM**.

---

## 1. Tổng quan kiến trúc

```
Ảnh mô xám (upload / demo)
   │  Grid slicing: ảnh > 256px → cắt N×M patch
   ▼
[1] Generator nhuộm màu ảo (256×256, [-1,1])
      ├─ Base Model : UNet 4 tầng + ConvTranspose  (pix2pix cơ bản)
      └─ My Model   : UNet + Attention Gate + PixelShuffle, D có Spectral Norm, loss L1 + SSIM
   ▼
[2] ResNet-18 (ImageNet pretrained, fine-tune toàn bộ) → P(Normal), P(Tumor)
   ▼
[3] Grad-CAM (layer4[-1], lớp Tumor) → threshold → morphology open/close → findContours → khoanh vùng
   ▼
[4] Hậu xử lý hiển thị: Lanczos ×4 (1024px) + CLAHE + unsharp mask + tăng saturation
   ▼
Flask (/api/analyze, /api/compare) hoặc Streamlit (Single / Multi-Model Comparison)
```

| Thành phần | Công nghệ |
|---|---|
| Deep learning | PyTorch, torchvision (ResNet-18), torchmetrics (PSNR, SSIM, LPIPS, FID), scikit-learn (metric phân loại) |
| Xử lý ảnh | OpenCV (CLAHE, morphology, contour), Pillow, NumPy |
| Web | Flask (REST API, upload multipart, giới hạn 32 MB), HTML/CSS/JS thuần; Streamlit (`st.cache_resource`) |
| Deploy | Streamlit Cloud; checkpoint tự tải từ Google Drive bằng `gdown` khi khởi động |

Dữ liệu: 3 loại mô (**hạch bạch huyết, tuyến tiền liệt, tiêu hoá**) × 2 lớp (normal/tumor); ~86k cặp ảnh train (21.571 batch × 4), **35.517 ảnh test** cho classifier. ~2.300 dòng Python + ~560 dòng JS.

---

## 2. Những gì đã làm

### Pipeline dữ liệu
- `preprocess.py`: sinh ảnh xám từ ảnh H&E gốc → tạo **cặp ảnh (xám, màu) có căn chỉnh pixel** để train Pix2Pix (thư mục `*_grayscale` song song thư mục gốc).
- `StainingDataset`: tự ghép cặp theo tên file, resize 256, chuẩn hoá `[-1, 1]` khớp đầu ra `Tanh`; bỏ qua file hỏng.
- `colored_create.py`: dùng generator tốt nhất (`gen_8`) **sinh ảnh nhuộm giả lập cho toàn bộ train/test** → classifier được train trên đúng phân phối ảnh mà nó sẽ gặp lúc inference (ảnh do GAN sinh ra, không phải ảnh nhuộm thật).

### Mô hình nhuộm màu – Base Model (`b_model.py`, `b_train.py`)
- Pix2Pix: **UNet** encoder 4 tầng (Conv stride 2 + BN + LeakyReLU), decoder ConvTranspose có **skip connection**; **PatchGAN discriminator** có điều kiện (concat ảnh vào + ảnh ra, 6 kênh).
- Loss: `BCEWithLogits (adversarial) + 100 × L1`; Adam `lr=2e-4, β=(0.5, 0.999)`.
- Lưu checkpoint đầy đủ (G, D, 2 optimizer, epoch) → **resume train** được trên laptop (train nhiều phiên).

### Mô hình nhuộm màu cải tiến – My Model (`m_model.py`, `m_train.py`)
- **Attention Gate** (Attention U-Net) trên mỗi skip connection: dùng tín hiệu decoder để làm nổi bật vùng cấu trúc (nhân/tế bào chất), lọc nhiễu từ encoder.
- **PixelShuffle (sub-pixel conv)** thay ConvTranspose ở decoder → giảm **checkerboard artifact**.
- **Spectral Normalization** cho discriminator → ổn định huấn luyện GAN.
- **One-sided/two-sided label smoothing** (real ∈ [0.9,1], fake ∈ [0,0.1]) → D không quá tự tin.
- Loss generator: `adv + 100·L1 + 10·(1 − SSIM)` → giữ cấu trúc vi mô, biên nhân sắc nét hơn.

### Đánh giá nhuộm màu (`b_test.py`, `m_test.py`)
- Đánh giá từng checkpoint bằng **PSNR, SSIM, LPIPS (AlexNet), FID**; xuất ảnh so sánh `xám | dự đoán | thật` và bảng tổng hợp.

| Model | Checkpoint | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| Base | gen_5 | 30.78 | 0.9738 | 0.0408 |
| **My Model** | gen_8 | **33.16** (+2.38 dB) | **0.9834** | **0.0292** (−28%) |

### Phân loại & khoanh vùng (`classifier_*.py`, `tissue_analyzer.py`)
- **ResNet-18 pretrained ImageNet**, thay FC bằng `Dropout(0.3) + Linear(512→2)`, fine-tune toàn bộ, Adam `lr=1e-4`, batch 16.
- Log đầy đủ metric y khoa: **Accuracy, Sensitivity, Specificity, Precision, F1, ROC-AUC**, confusion matrix.
- Kết quả tốt nhất (epoch 7) trên **35.517 ảnh test**: Acc **92.86%**, Sensitivity **94.20%**, Specificity **91.24%**, F1 **93.52%**, AUC **0.9784**.
- **Grad-CAM tự viết bằng forward/backward hook** (`register_full_backward_hook`, gỡ hook trong `finally`): gradient lớp Tumor → GAP → trọng số kênh → ReLU → chuẩn hoá → resize.
- **Từ heatmap ra vùng khoanh**: ngưỡng động `max(0.4, 0.55·max)`, morphology close/open (kernel elip 7×7), `findContours`, lọc vùng nhỏ (area > 45, r > 6), vẽ vòng tròn + contour + nhãn xác suất.

### Ứng dụng
- `TissueAnalyzer`: lớp service dùng chung cho Flask và Streamlit; **cache model theo (loại, checkpoint)**, tự chọn checkpoint tốt nhất, tự tải checkpoint từ Google Drive nếu thiếu.
- **Grid slicing** cho ảnh lớn: cắt thành các patch ~256px, chạy pipeline từng patch, hiển thị dạng lưới.
- Chế độ **so sánh Base vs My Model** trên cùng ảnh (Flask `/compare`, Streamlit "Multi-Model Comparison").
- Flask REST API: `/api/checkpoints`, `/api/samples`, `/api/analyze`, `/api/compare`; kiểm tra đuôi file, đặt tên upload bằng UUID.
- `generate_grids.py`: sinh ảnh lưới minh hoạ (Ground Truth | Grayscale | Staining | Predict) cho README.

---

## 3. Gợi ý ghi vào CV

**TrueTissue – AI nhuộm màu ảo & phát hiện bất thường trên ảnh mô bệnh học** — *AI Engineer* | PyTorch, GAN (Pix2Pix), Attention U-Net, ResNet-18, Grad-CAM, OpenCV, Flask, Streamlit
- Xây dựng mô hình **virtual H&E staining** dạng Pix2Pix (UNet + PatchGAN) chuyển ảnh mô xám thành ảnh nhuộm màu trên 3 loại mô (hạch bạch huyết, tiền liệt tuyến, tiêu hoá).
- Cải tiến kiến trúc bằng **Attention Gate, PixelShuffle decoder, Spectral Norm, label smoothing và SSIM loss** → PSNR **30.78 → 33.16 dB**, SSIM **0.974 → 0.983**, LPIPS giảm **28%** so với baseline.
- Fine-tune **ResNet-18** phân loại Normal/Tumor trên ảnh nhuộm ảo: Accuracy **92.9%**, Sensitivity **94.2%**, ROC-AUC **0.978** (35.5k ảnh test); cài đặt **Grad-CAM** + morphology để khoanh vùng nghi ngờ.
- Đóng gói pipeline end-to-end (slicing ảnh lớn → nhuộm → phân loại → giải thích) thành web app **Flask** và **Streamlit** (đã deploy), có chế độ so sánh 2 mô hình; toàn bộ quá trình train thực hiện trên **CPU, 8 GB RAM**.

> ⚠️ Trước khi nộp CV:
> - Repo có **2 tác giả commit** (`Thanh`, `nltt1010`). Nếu là đồ án nhóm, ghi rõ quy mô nhóm và phần bạn làm.
> - Ghi **tên dataset** (nguồn ảnh 3 loại mô) – README chưa có, người phỏng vấn chắc chắn hỏi.
> - Ảnh "xám" được **tạo từ ảnh H&E bằng `cvtColor`**, không phải ảnh mô chưa nhuộm thật → nên viết "trên ảnh xám tổng hợp" hoặc chuẩn bị giải thích (xem câu 3 mục 4). Đừng ghi "thay thế nhuộm hoá học" trên CV.
> - Checkpoint tốt nhất (gen_5/gen_8/epoch 7) được **chọn trên tập test** và staining chỉ đo trên **100 ảnh test đầu tiên** → xem mục 5; nên sửa lại số liệu hoặc ghi chú trung thực.

---

## 4. Câu hỏi phỏng vấn (kèm ý trả lời)

### A. Bài toán & dữ liệu

1. **Virtual staining là gì, giải quyết vấn đề gì?**
   → Dùng mô hình sinh ảnh để tạo ảnh "như đã nhuộm H&E" từ ảnh mô chưa nhuộm (ảnh tự phát quang, brightfield, phase…). Lợi ích: tiết kiệm thời gian, hoá chất, giữ lại mô cho xét nghiệm khác, nhuộm nhất quán giữa các lab.

2. **Tại sao là bài toán image-to-image có giám sát (Pix2Pix) chứ không phải CycleGAN?**
   → Có **cặp ảnh căn chỉnh pixel** (xám ↔ màu) → dùng được L1 loss trực tiếp, hội tụ nhanh, ổn định hơn. CycleGAN dùng khi không có cặp (ảnh unstained và stained từ hai lát cắt khác nhau), đổi lại dễ "bịa" cấu trúc.

3. **⭐ Ảnh xám của bạn từ đâu ra? Có phải ảnh mô chưa nhuộm thật không?** *(câu nguy hiểm nhất)*
   → Thành thật: ảnh xám sinh từ ảnh H&E bằng `cv2.cvtColor(BGR2GRAY)` nên bài toán thực chất là **tô màu lại (re-colorization)** ảnh H&E, dễ hơn virtual staining thật vì thông tin độ sáng của hematoxylin/eosin vẫn còn trong ảnh xám. Ảnh unstained thật có tương phản rất khác (domain gap) → muốn áp dụng thực tế cần dữ liệu cặp unstained–stained đăng ký ảnh (registration). Đây là hướng phát triển tiếp. Trả lời thẳng như vậy được đánh giá cao hơn là né.

4. **Dataset có mất cân bằng không? Chia train/test theo bệnh nhân hay theo ảnh?**
   → *(Tự kiểm tra và chuẩn bị.)* Nếu các patch từ cùng một bệnh nhân/slide nằm ở cả train và test thì metric bị **lạc quan quá** (data leakage). Cách đúng: split theo patient/slide ID.

### B. GAN & kiến trúc nhuộm màu

5. **Giải thích Pix2Pix: G và D học gì? Vì sao cần cả L1 và adversarial loss?**
   → G: xám → màu; D: phân biệt cặp (xám, màu thật) với (xám, màu giả). L1 kéo ảnh về đúng màu tổng thể nhưng một mình nó cho ảnh **mờ** (trung bình hoá các khả năng); adversarial loss ép chi tiết tần số cao (texture) trông thật. λ=100 vì L1 có biên độ nhỏ hơn nhiều so với BCE.

6. **PatchGAN là gì? Tại sao không dùng D phân loại cả ảnh?**
   → D trả về bản đồ N×N, mỗi ô đánh giá một receptive field (patch). L1 đã lo phần tần số thấp, D chỉ cần lo texture cục bộ → ít tham số, nhanh, áp dụng được cho mọi kích thước ảnh.

7. **Tại sao UNet cần skip connection?**
   → Input và output cùng cấu trúc không gian; skip connection chuyển trực tiếp chi tiết biên (đường viền nhân, màng tế bào) từ encoder sang decoder, tránh mất thông tin ở bottleneck.

8. **Attention Gate hoạt động thế nào?**
   → Nhận `g` (đặc trưng decoder, ngữ cảnh) và `x` (skip từ encoder), chiếu cả hai qua conv 1×1, cộng, ReLU, conv 1×1 → Sigmoid ra **bản đồ trọng số α ∈ [0,1]** theo từng pixel, rồi `x · α`. Model học giữ lại vùng quan trọng và triệt tiêu nhiễu nền trước khi concat. (Ở code, `g` và `x` cùng độ phân giải nên không cần resample như bản gốc của Oktay et al.)

9. **Checkerboard artifact là gì? Tại sao PixelShuffle giúp?**
   → ConvTranspose stride 2 với kernel 4 tạo **overlap không đều** giữa các vị trí output → hoa văn ô cờ. PixelShuffle: conv thường ra `C·r²` kênh rồi sắp xếp lại thành `r×` độ phân giải → mỗi pixel output có đóng góp đều. (Có thể nhắc thêm ICNR init để triệt hẳn.)

10. **Spectral Normalization để làm gì?**
    → Chia trọng số mỗi lớp cho giá trị kỳ dị lớn nhất (power iteration) → D là hàm **Lipschitz ≤ 1**, gradient cho G mượt, tránh D quá mạnh làm G không học được. Lưu ý: code vẫn giữ BatchNorm sau SN – có thể làm SN kém hiệu quả, nhiều paper bỏ BN trong D khi dùng SN.

11. **Label smoothing giúp gì trong GAN?**
    → Không ép D ra xác suất 1/0 tuyệt đối → D bớt tự tin, gradient không bão hoà, giảm overfit của D. Thường chỉ làm mượt nhãn thật (one-sided); code làm cả hai phía (fake ∈ [0, 0.1]) – Salimans et al. khuyên **không** smooth nhãn fake.

12. **Sao thêm SSIM loss? Có vấn đề gì khi báo SSIM tăng?**
    → SSIM đo tương đồng cấu trúc (luminance, contrast, structure) cục bộ, gần cảm nhận người hơn L1. Nhưng **My Model tối ưu SSIM trực tiếp** nên SSIM tăng một phần là "tất yếu" → nên dựa thêm vào **LPIPS** (không tối ưu trực tiếp) để chứng minh cải thiện, và đánh giá bởi chuyên gia giải phẫu bệnh.

13. **Đọc log thấy G_loss dao động 4 → 23, D_loss 0.2 → 2. Có phải train lỗi?**
    → Loss GAN không giảm đơn điệu như supervised; đó là trò chơi minimax. Quan trọng là không có **mode collapse** (D_loss → 0, G_loss tăng mãi) và chất lượng trên validation tăng. Vì vậy chọn checkpoint bằng PSNR/SSIM/LPIPS chứ không dựa vào loss.

14. **PSNR, SSIM, LPIPS, FID khác nhau thế nào? FID dùng ở đây có tin được không?**
    → PSNR: sai số pixel (MSE, log scale); SSIM: cấu trúc cục bộ; LPIPS: khoảng cách đặc trưng mạng sâu, gần cảm nhận người; FID: khoảng cách phân phối đặc trưng Inception giữa tập thật và tập sinh. FID với **100 ảnh và feature=64** rất nhiễu → không báo trong README là đúng.

15. **Train GAN trên CPU 8GB làm thế nào?**
    → Ảnh 256², batch 4, mạng nông (4 tầng), lưu checkpoint đầy đủ (G, D, optimizer, epoch) mỗi epoch để **resume** qua nhiều phiên. Nếu có thêm thời gian: mixed precision trên GPU, `num_workers` cho DataLoader, gradient accumulation.

### C. Phân loại & Grad-CAM

16. **Tại sao train classifier trên ảnh nhuộm ảo mà không phải ảnh thật?**
    → Lúc inference classifier nhận ảnh do GAN sinh → train trên cùng phân phối để tránh domain shift. Nhược điểm: classifier phụ thuộc vào một checkpoint GAN cụ thể; đổi generator (vd. Base Model) là lệch phân phối. Repo có `Grid_real_clf_*` để so với ảnh thật.

17. **Vì sao chọn ResNet-18? Fine-tune toàn bộ hay freeze?**
    → Nhẹ, chạy được CPU, pretrained ImageNet cho đặc trưng cạnh/texture tốt. Dữ liệu lớn (~86k ảnh) nên fine-tune toàn bộ với lr nhỏ (1e-4). Lưu ý: code không normalize theo mean/std ImageNet → vẫn học được vì fine-tune toàn bộ, nhưng đúng chuẩn nên normalize để khớp BN pretrained.

18. **Trong y khoa nên ưu tiên metric nào?**
    → **Sensitivity (recall lớp Tumor)** – bỏ sót ung thư nguy hiểm hơn báo nhầm; kèm Specificity, AUC. Ngưỡng hiện tại là argmax (≈0.5) → nên chọn ngưỡng trên validation theo mục tiêu sensitivity (ROC curve), và calibrate xác suất (temperature scaling) trước khi hiển thị "%".

19. **Giải thích Grad-CAM. Tại sao lấy `layer4[-1]`?**
    → Gradient của logit lớp Tumor theo feature map conv cuối → trung bình không gian ra trọng số từng kênh → tổng có trọng số các activation → ReLU (chỉ giữ ảnh hưởng dương). `layer4` có ngữ nghĩa cao nhất nhưng độ phân giải thấp (8×8 với input 256) → heatmap thô; vì vậy vùng khoanh chỉ là gợi ý, **không phải segmentation**.

20. **Vùng khoanh từ Grad-CAM có đáng tin không? Làm sao đánh giá?**
    → Không có nhãn vùng (chỉ nhãn ảnh) nên đây là **weakly-supervised localization**, chưa được định lượng. Muốn đánh giá cần mask/annotation (vd. Camelyon16 có annotation khối u) → đo IoU/Dice, hoặc chuyển sang mô hình segmentation thật.

21. **Bước "upscale 4x + làm sắc nét" có phải super-resolution không?**
    → Không – là nội suy Lanczos + CLAHE + unsharp mask + tăng saturation (xử lý ảnh cổ điển, không thêm thông tin). Nó **thay đổi màu** so với output model nên chỉ dùng để hiển thị; mọi đánh giá dùng ảnh 256 gốc. Muốn SR thật: Real-ESRGAN/SwinIR.

### D. Hệ thống & triển khai

22. **Làm sao xử lý ảnh lớn (whole-slide image)?**
    → Hiện tại cắt lưới patch không chồng lấn, mỗi patch resize về 256 (có thể méo tỉ lệ) và xử lý độc lập → có thể lệch màu giữa các patch, lộ đường nối. Cải tiến: **sliding window có overlap + blending** (Gaussian weight), giữ đúng độ phóng đại; với WSI thật dùng OpenSlide + tile pyramid.

23. **Deploy Streamlit Cloud mà checkpoint không lên được GitHub — xử lý thế nào?**
    → Lưu checkpoint trên Google Drive, khi khởi động tự tải bằng `gdown` theo file ID nếu thiếu; model được cache bằng `st.cache_resource` (Streamlit) và dict cache (Flask). Tốt hơn: Hugging Face Hub / Git LFS, có checksum và version.

24. **Tăng tốc inference thế nào?**
    → Batch nhiều patch một lần thay vì từng patch; `torch.inference_mode()`; export **ONNX / TorchScript**, quantization INT8 cho CPU; chạy so sánh 2 model song song; Grad-CAM chỉ tính khi cần.

25. **Phần khó nhất? / Nếu làm lại?**
    → *Gợi ý:* ổn định GAN trên CPU với tài nguyên hạn chế; biến heatmap Grad-CAM thô thành vùng khoanh sạch (ngưỡng động + morphology). Làm lại: dữ liệu unstained thật, split theo bệnh nhân, validation set riêng, augmentation (flip/rotate/color jitter), segmentation thay Grad-CAM, đánh giá cùng bác sĩ.

---

## 5. Điểm yếu phát hiện khi review code (nên sửa trước khi đi phỏng vấn)

| Vấn đề | Vị trí | Hướng sửa |
|---|---|---|
| **Chọn checkpoint trên tập test** (gen_5, gen_8, "best at epoch 7" đều chọn theo kết quả test) → số liệu báo cáo bị lạc quan (selection bias) | `b_test.py`, `m_test.py`, `classifier_test.py`, README | Tách **validation set** từ train, chọn checkpoint trên val, chỉ chạy test **một lần** với checkpoint đã chọn |
| Metric nhuộm màu chỉ tính trên **100 ảnh đầu tiên** (`MAX_TEST_IMAGES=100`, `shuffle=False`) → có thể chỉ thuộc 1 loại mô / 1 lớp | `b_test.py`, `m_test.py` | Đánh giá toàn bộ test, hoặc lấy mẫu phân tầng; báo cáo riêng theo loại mô và lớp, kèm độ lệch chuẩn |
| `cls_best.pth` được lưu theo **accuracy trên train** (không có validation) | `classifier_train.py` | Đánh giá val mỗi epoch, lưu best theo val AUC / sensitivity; thêm early stopping |
| Ảnh xám tổng hợp từ H&E → README nói "thay thế nhuộm hoá học" là quá lời | `preprocess.py`, README | Ghi rõ giới hạn trong README; nếu được, thử trên dữ liệu unstained thật |
| Chưa ghi tên dataset, không chia theo bệnh nhân, không có augmentation | README, `utils.py` | Ghi nguồn dataset + license; split theo patient; flip/rotate/color jitter |
| **Flask `debug=True` trên `0.0.0.0`** → Werkzeug debugger cho phép chạy code tùy ý nếu lộ ra mạng | `app/app.py` | `debug=False`, chạy bằng gunicorn |
| **Path traversal**: `sample_path` nhận đường dẫn tuỳ ý từ client; `stain_ckpt` / `cls_ckpt` được nối thẳng vào thư mục rồi `torch.load` → kết hợp với file upload có thể nạp file pickle tuỳ ý (nguy cơ RCE với torch < 2.6) | `app/app.py`, `tissue_analyzer.py` | Chỉ nhận ID mẫu từ danh sách cho phép; kiểm tra tên checkpoint nằm trong `get_available_checkpoints()`; `torch.load(..., weights_only=True)` |
| Upload không kiểm tra nội dung ảnh; Streamlit ghi file theo `uploaded_file.name` vào thư mục tạm dùng chung; `static/uploads` & `outputs` không bao giờ dọn | `app/app.py`, `app_streamlit.py` | Decode thử bằng OpenCV, giới hạn kích thước; đặt tên UUID; job dọn file cũ |
| Grid slicing không overlap, resize méo tỉ lệ; mỗi patch chạy riêng (không batch); so sánh 2 model chạy tuần tự, classifier chạy 2 lần | `tissue_analyzer.py` | Sliding window + blending; batch inference; cache kết quả |
| Phần "Upscale 4x" chỉ là nội suy + làm nét, nhưng README gọi là "Sharpness Enhancement" như một bước của AI | `upscale_and_enhance` | Ghi rõ là hậu xử lý hiển thị, hoặc dùng mô hình SR thật |
| Classifier không normalize theo ImageNet; threshold cứng 0.5; "%" hiển thị là softmax chưa calibrate | `utils.py`, `tissue_analyzer.py` | Normalize mean/std; chọn ngưỡng theo ROC trên val; temperature scaling |
| `requirements.txt` thiếu `torchmetrics`, `scikit-learn`; `preprocess.py` import `albumentations` nhưng không dùng | repo | Tách `requirements.txt` (deploy) và `requirements-train.txt`; bỏ import thừa |
| Repo lẫn rác: `temp_old.py` (50 KB, encoding UTF-16 lỗi), `train_log.txt` (1,1 MB) bị commit dù `.gitignore` có `*.txt`, ảnh upload test, dòng `DEBUG:` còn trong UI Streamlit, `UPLOADS_DIR = Path(__path__[0]) if hasattr(app,'__path__')…` khó hiểu, code train/test của base & my model gần như copy nguyên | repo | Xoá file thừa (`git rm --cached`), bỏ debug, gom thành 1 script train/test có tham số `--model base|my` (argparse/config YAML) |
| Không có test, không seed (kết quả không tái lập được), hard-code `RESUME_CHECKPOINT = gen_6.pth` | các script train | `torch.manual_seed`, config file, unit test cho dataset/pipeline |

> Mẹo: câu chuyện tốt nhất để kể là **"tôi nhận ra cách đánh giá của mình có vấn đề và đã sửa"** – ví dụ phát hiện chọn checkpoint trên test, chỉ đo 100 ảnh, ảnh xám là tổng hợp → tách validation, đánh giá lại, báo cáo trung thực. Với vị trí AI, hiểu rõ **giới hạn của số liệu** quan trọng hơn con số đẹp.
