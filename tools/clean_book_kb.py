"""Deterministic KB cleaner, Formula Bank upgrader, Table Card builder, and Glossary expander."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Safe, unambiguous OCR typo replacements (tuple of (pattern, replacement))
EXACT_OCR_REPLACEMENTS: List[Tuple[str, str]] = [
    ("uiễn thông", "viễn thông"),
    ("ta can phân biệt", "ta cần phân biệt"),
    ("ta can ", "ta cần "),
    ("can phân biệt", "cần phân biệt"),
    ("mang máy tính", "mạng máy tính"),
    ("tinh năng thời gian thực", "tính năng thời gian thực"),
    ("Đồi với", "Đối với"),
    ("Ghép nói thiết bị", "Ghép nối thiết bị"),
    ("quá trin’:", "quá trình"),
    ("quá trin':", "quá trình"),
    ("quá trin'", "quá trình"),
    ("Một sd lượng lớn", "Một số lượng lớn"),
    ("Một lằn nữa", "Một lần nữa"),
    ("nhiều lằn", "nhiều lần"),
    ("vài lằn", "vài lần"),
    ("16 lằn", "16 lần"),
    ("lằn lượt", "lần lượt"),
    ("lằn thứ", "lần thứ"),
    ("mười lan xung đột", "mười lần xung đột"),
    ("phằn mềm", "phần mềm"),
    ("chan đoán", "chẩn đoán"),
    ("cảnh báo va dữ liệu", "cảnh báo và dữ liệu"),
    ("Mởra nhiều", "Mở ra nhiều"),
    ("đề ghép nối", "để ghép nối"),
    ("bắt cứ", "bất cứ"),
    ("cảnh giác lẫn nhau", "cảnh giới lẫn nhau"),
    ("tắt cả", "tất cả"),
    ("điều kiện rang buộc", "điều kiện ràng buộc"),
    ("chiều dai dây dan", "chiều dài dây dẫn"),
    ("ta thay rằng", "ta thấy rằng"),
    ("Association va TIA", "Association và TIA"),
    ("da xây dung va phát triển", "đã xây dựng và phát triển"),
    ("thay thé bằng", "thay thế bằng"),
    ("ngắn va tốc độ", "ngắn và tốc độ"),
    ("nhịp tiếp thep", "nhịp tiếp theo"),
    ("hao tồn nguồn", "hao tốn nguồn"),
    ("từ O tới 2'—1", "từ 0 tới 2^i - 1"),
    ("sẽ là O, 1, 2 hoặc 3", "sẽ là 0, 1, 2 hoặc 3"),
    ("SwiftNet va Foundation", "SwiftNet và Foundation"),
    ("da được dua vào", "đã được đưa vào"),
    ("Chuẩn mới này van đang", "Chuẩn mới này vẫn đang"),
    ("Sử dụng bộ lập trong mạng LAN 802.3 chuyển mạch", "Sử dụng bộ lặp trong mạng LAN 802.3 chuyển mạch"),
    ("đo lường, điều khiển va tự động hóa", "đo lường, điều khiển và tự động hóa"),
    ("đơn giản hóa va nâng cao", "đơn giản hóa và nâng cao"),
    ("van đề", "vấn đề"),
    ("Van đề", "Vấn đề"),
    ("VAn đề", "Vấn đề"),
    ("tài nguyên nối mang", "tài nguyên nối mạng"),
    ("ghép nối mang", "ghép nối mạng"),
    ("nối mang", "nối mạng"),
    ("Một mang có cấu trúc", "Một mạng có cấu trúc"),
    ("của lớp mang", "của lớp mạng"),
    ("trong mang chuyển mạch", "trong mạng chuyển mạch"),
    ("quan tri mang", "quản trị mạng"),
    ("phuc vu quan ly", "phục vụ quản lý"),
    ("tra cttu", "tra cứu"),
    ("tinh chất", "tính chất"),
    ("tính chat", "tính chất"),
    ("tin hiệu", "tín hiệu"),
    ("tan số", "tần số"),
    ("dải tan", "dải tần"),
    ("Dai tần", "Dải tần"),
    ("kỹ thuat", "kỹ thuật"),
    ("giao thuc", "giao thức"),
    ("dieu khien", "điều khiển"),
    ("truyen thong", "truyền thông"),
    ("du lieu", "dữ liệu"),
    ("khong ", "không "),
    ("duoc ", "được "),
    ("cua ", "của "),
]

_BULLET_CORRUPT_RE = re.compile(r"(?m)^[¢•·]\s+")
_VA_OCR_RE = re.compile(r"\bva\b(?!\s+(?:chạm|đập))")
_DA_OCR_RE = re.compile(
    r"\bda\s+(nhận|được|xây|phải|đưa|có|dùng|phân|qui|quy|nói|nêu|trình|tạo|thiết|đạt|chứng|mô|đề|sử|áp|bắt|chọn|gửi|làm|chuyển|biết|hình|phát|cho|trở|từng)\b"
)

FORMULA_BANK_TEXT = """Bảng công thức chuẩn hóa (Giáo trình Mạng truyền thông công nghiệp — Hoàng Minh Sơn, 2006):

1. Thời gian bit / Chu kỳ bit (trang 18):
   - T_B = 1 / v (giây), với v là tốc độ bit (bit/s).
   - Tốc độ bit: v = f * n, với f là tần số nhịp (Baud), n là số bit mỗi nhịp. Khi n = 1: v = f, T_B = 1 / f, 1 Baud = 1 bit/s.
   - Python: `TB = 1.0 / v`

2. Hệ số giảm tốc độ truyền và thời gian lan truyền tín hiệu (trang 19):
   - k = 1 / sqrt(epsilon), với epsilon là hằng số điện môi của lớp cách ly.
   - T_S = l / (k * c), với l là chiều dài dây dẫn (m), c = 300_000_000 m/s.
   - Với cáp cách điện Polyethylen (epsilon = 2.3) hoặc cáp quang: k ≈ 0.67 (hoặc dùng 1/sqrt(2.3) ≈ 0.659), sách lấy T_S (giây) = l (mét) / 200_000_000.
   - Tỷ số thời gian lan truyền và chu kỳ bit: ratio = T_S / T_B = (l / 200_000_000) / (1 / v) (hoặc dùng k = 1 / math.sqrt(eps) nếu đề cho eps và k không làm tròn).
   - Python: `k = 1.0 / math.sqrt(eps)` -> `TS = l / (k * 3e8)` hoặc `TS = l / 200_000_000`; `TB = 1.0 / v`; `ratio = TS / TB`.

3. Quy đổi đơn vị chuẩn trong sách (trang 13, 18, 19):
   - Lượng thông tin: 1 kbit = 1024 bit, 1 Mbit = 1024 kbit, 1 Gbit = 1024 Mbit, 1 byte = 8 bit.
   - Tốc độ truyền: 1 kbit/s (kbps) = 1000 bit/s; 1 Mbit/s (Mbps) = 1_000_000 bit/s; 1 Gbit/s = 1_000_000_000 bit/s.
   - Thời gian: 1 s = 10^3 ms = 10^6 us (µs) = 10^9 ns. Chiều dài: 1 km = 1000 m.

4. Điều kiện ràng buộc CSMA/CD (trang 64, 229):
   - Thời gian gửi 1 bức điện (n bit) phải lớn hơn 2 * T_S: (n / v) > 2 * T_S.
   - Với k = 0.67 (k*c ≈ 200_000_000 m/s): l * v < 100_000_000 * n  =>  n_min = l * v / 100_000_000 (bit) hoặc l_max = 100_000_000 * n / v (m).
   - Python: `n_min = (l * v) / 100_000_000`

5. Điều kiện ràng buộc CSMA/CA (trang 65–66):
   - Thời gian bit T_B = 1 / v > 2 * T_S  <=>  l * v < 100_000_000 (với k = 0.67).
   - Ví dụ v = 1 Mbit/s => l < 100 m; v = 50 kbit/s => l_max = 1000 m (thực tế CAN).
   - Python: `l_max = 100_000_000 / v`

6. Thời gian trung bình giữa hai lần lỗi T_MTBF (trang 68):
   - T_MTBF = n / (v * R), với n: chiều dài bức điện (bit), v: tốc độ truyền (bit/s), R: tỉ lệ lỗi còn lại.
   - Ngược lại: R = n / (v * T_MTBF). (1 ngày = 86400 s; 1 năm ≈ 365 * 86400 s).
   - Python: `T_mtbf = n / (v * R)`

7. Khoảng cách Hamming HD (trang 68–72):
   - HD = k + 1, với k là số bit lỗi tối đa đảm bảo phát hiện chắc chắn.
   - Bit chẵn lẻ 1 chiều (1D parity): phát hiện chắc chắn k = 1 bit lỗi => HD = 2.
   - Bit chẵn lẻ 2 chiều (2D parity): HD = 4. Bus trường thông dụng: HD = 4; độ tin cậy rất cao: HD = 6.

8. Hiệu suất truyền dữ liệu E (trang 69–70):
   - E = m * ((1 - p) ** n) / n, với m: số bit dữ liệu hữu ích, n: tổng chiều dài bức điện (bit), p: tỉ lệ bit lỗi.
   - Python: `E = m * ((1.0 - p) ** n) / n`

9. RS-485 điện áp chế độ chung và tải (trang 84, 93):
   - V_CM = V_OS + V_NOISE + V_GPD.
   - Tối đa 32 tải đơn vị (1 mA/tải = 32 mA); hai trở đầu cuối 120 Ohm song song = 60 Ohm (dòng 25 mA ở 1.5 V); tổng dòng driver >= 60 mA.

10. Định lý Nyquist — kênh KHÔNG nhiễu (trang 102):
   - Tốc độ bit tối đa: C_max = 2 * H * math.log2(X) (bit/s), với H là băng thông (Hz), X là số mức trạng thái tín hiệu.
   - Với tín hiệu nhị phân (X = 2): C_max = 2 * H.
   - Python: `C_max = 2 * H * math.log2(X)`

11. Định lý Shannon — kênh CÓ nhiễu (trang 102–103):
   - Tốc độ bit tối đa: C_max = H * math.log2(1 + S_N) (bit/s), với H là băng thông (Hz), S_N = S/N là tỉ lệ tín hiệu/nhiễu (tỉ số công suất tuyến tính, nếu cho dB thì S_N = 10**(dB/10)).
   - Công thức ĐẢO tìm S/N khi biết C_max và H: S_N = (2 ** (C_max / H)) - 1 (CHÚ Ý: dùng lũy thừa cơ số 2: `2 ** (C_max / H) - 1`, KHÔNG dùng `math.exp`).
   - Python: `C_max = H * math.log2(1 + S_N)` ; `S_N = (2 ** (C_max / H)) - 1`

12. Cáp quang — phản xạ toàn phần (trang 108):
   - Điều kiện phản xạ toàn phần (theo công thức trong sách): alpha >= math.atan(n1 / n2) (góc lệch so với trục giao).
   - Góc lệch tối đa phi so với chiều dọc cáp dẫn (khẩu độ số): math.sin(phi) = math.sqrt(n1**2 - n2**2).

13. AS-i chu kỳ bus (trang 206–211):
   - Tốc độ cố định v = 167 kbit/s => T_B = 6 us. Mỗi trao đổi chủ-tớ mất 25 thời gian bit (14 bit gọi + 3–8 bit nghỉ + 7 bit trả lời).
   - Với 31 trạm tớ không lỗi (33 bức điện gồm 31 trao đổi + 2 thông báo tham số): T_cycle = 33 * 25 * 6 us = 4.95 ms.
   - Nếu có e bức điện lỗi phải gửi lại: T_cycle = (33 + e) * 25 * 6 us.
   - Python: `T_ms = (N_frames * 25 * 6e-6) * 1e3`

14. Ethernet — hiệu suất tối ưu và Binary Exponential Backoff BEB (trang 229–231):
   - Hiệu suất tối ưu: eta = 1 / (1 + 2 * e * v * l / (c * n)).
   - BEB: sau xung đột thứ i, chọn ngẫu nhiên số khe chờ trong [0, 2**i - 1] (giữ tối đa 1023 sau lần 10, báo lỗi sau 16 lần).
   - Xác suất 2 trạm tiếp tục xung đột ở lần thứ i (i > 2): p(i) = p(i - 1) / (2 ** (i - 1)), với p(2) = 0.5, p(3) = 0.125, p(4) = 0.015625.
   - Python: `p = 0.5; for k in range(3, i + 1): p /= (2 ** (k - 1))`

15. Thời gian truyền khung:
   - T_tx = L_frame / v (L_frame tính bằng bit, v tính bằng bit/s).
"""


TABLE_CARDS: List[Dict[str, Any]] = [
    {
        "chunk_id": "tbl-hierarchy",
        "type": "table",
        "chapter": "Chương 1: Mở đầu",
        "section": "1.3 Mô hình phân cấp chức năng & phân loại mạng công nghiệp (Hình 1.2, trang 5–8)",
        "page_start": 5,
        "page_end": 8,
        "text": (
            "Bảng tổng hợp Mô hình phân cấp chức năng và 4 cấp mạng của công ty sản xuất công nghiệp (Hình 1.2, trang 5–8):\n"
            "- Thứ tự 5 cấp chức năng từ DƯỚI LÊN TRÊN: (1) Chấp hành -> (2) Điều khiển -> (3) Điều khiển giám sát -> (4) Điều hành sản xuất -> (5) Quản lý công ty.\n"
            "- Thứ tự 4 cấp mạng truyền thông đi từ DƯỚI LÊN TRÊN: (1) Bus trường / Bus thiết bị / Bus cảm biến-chấp hành -> (2) Bus hệ thống / Bus quá trình / Bus điều khiển -> (3) Mạng xí nghiệp -> (4) Mạng công ty.\n"
            "- Thứ tự từ TRÊN XUỐNG DƯỚI: Mạng công ty -> Mạng xí nghiệp -> Bus hệ thống -> Bus trường.\n"
            "- Các hệ thống bus trường hoặc bus cảm biến/chấp hành sử dụng rộng rãi (trang 6): PROFIBUS, ControlNet, INTERBUS, CAN, WorldFIP, P-NET, Modbus, Foundation Fieldbus, DeviceNet, AS-i, EIB, Bitbus.\n"
            "- Các hệ thống bus hệ thống / bus điều khiển (trang 7–8): Industrial Ethernet, Foundation Fieldbus HSE, Ethernet/IP, PROFIBUS-FMS, ControlNet, Modbus Plus.\n"
            "- Mạng xí nghiệp (trang 8): mạng LAN văn phòng (Ethernet, Token-Ring trên cơ sở TCP/IP, IPX/SPX).\n"
            "- Mạng công ty (trang 8): đường cao tốc hạ tầng, gần với mạng viễn thông/WAN: Fast Ethernet, FDDI, ATM."
        ),
        "doc2query": [
            "Thứ tự các cấp mạng từ dưới lên trên trong mô hình phân cấp chức năng",
            "Những hệ thống nào thuộc nhóm bus trường hoặc bus cảm biến chấp hành?",
            "ATM, FDDI, IPX/SPX thuộc mạng xí nghiệp hay mạng công ty?",
        ],
    },
    {
        "chunk_id": "tbl-osi-tcpip",
        "type": "table",
        "chapter": "Chương 2: Cơ sở kỹ thuật",
        "section": "2.4.4–2.4.5 Mô hình tham chiếu OSI và kiến trúc TCP/IP (Hình 2.16, 2.18, trang 40–50)",
        "page_start": 40,
        "page_end": 50,
        "text": (
            "Bảng so sánh mô hình tham chiếu ISO/OSI (7 lớp) và kiến trúc giao thức TCP/IP (5 lớp theo Hình 2.18, trang 40–49):\n"
            "- Mô hình OSI chia chức năng truyền thông thành 7 lớp (từ dưới lên): 1. Lớp vật lý (Physical), 2. Lớp liên kết dữ liệu (Data Link: MAC + LLC), 3. Lớp mạng (Network), 4. Lớp vận chuyển (Transport), 5. Lớp kiểm soát nối / Phiên (Session), 6. Lớp biểu diễn dữ liệu (Presentation), 7. Lớp ứng dụng (Application).\n"
            "- Các hệ thống bus trường thường chỉ thực hiện lớp 1, 2 và 7 (hoặc 1, 2 như PROFIBUS-DP/PA).\n"
            "- Kiến trúc TCP/IP trong sách gồm 5 lớp (Hình 2.18, trang 48–49):\n"
            "  + Lớp ứng dụng (tương ứng lớp 5–7 OSI): FTP (File Transfer Protocol), TELNET, SMTP (Simple Mail Transfer Protocol), SNMP (Simple Network Management Protocol), DNS (Domain Name Service).\n"
            "  + Lớp vận chuyển (tương ứng lớp 4 OSI): TCP, UDP (User Datagram Protocol — làm cơ sở cho SNMP).\n"
            "  + Lớp Internet (tương ứng lớp 3 OSI): IP, ICMP, ARP, RARP.\n"
            "  + Lớp truy nhập mạng (tương ứng lớp 2 OSI).\n"
            "  + Lớp vật lý (tương ứng lớp 1 OSI)."
        ),
        "doc2query": [
            "Mô hình tham chiếu OSI có bao nhiêu lớp?",
            "Trong kiến trúc TCP/IP những giao thức nào thuộc lớp ứng dụng?",
            "ARP, RARP và ICMP thuộc lớp nào trong TCP/IP?",
        ],
    },
    {
        "chunk_id": "tbl-bus-access",
        "type": "table",
        "chapter": "Chương 2: Cơ sở kỹ thuật",
        "section": "2.5 Phân loại các phương pháp truy nhập bus (Hình 2.19, trang 56–66)",
        "page_start": 56,
        "page_end": 66,
        "text": (
            "Bảng phân loại phương pháp truy nhập bus (Hình 2.19, trang 56–66):\n"
            "- Nhóm Truy nhập tiền định (Deterministic — có tính năng thời gian thực):\n"
            "  + Kiểm soát tập trung: Chủ/tớ (Master/Slave - hỏi tuần tự polling) và TDMA (phân chia thời gian theo khe time slot).\n"
            "  + Kiểm soát phân tán: Token Passing — hai dạng Token Ring (sách ghi chuẩn IEEE 802.4, trang 60) và Token Bus (sách ghi chuẩn IEEE 802.5, trang 60).\n"
            "  + Kết hợp Multi-Master: Token Passing giữa các Master + Master/Slave với Slave (tiêu biểu PROFIBUS).\n"
            "- Nhóm Truy nhập ngẫu nhiên (Random/Stochastic):\n"
            "  + Nhận biết xung đột: CSMA/CD (Ethernet IEEE 802.3; điều kiện lv < 100.000.000 * n).\n"
            "  + Tránh xung đột: CSMA/CA (CAN; bit trội 0 lấn bit lặn 1; điều kiện lv < 100.000.000)."
        ),
        "doc2query": [
            "Phân loại các phương pháp truy nhập bus tiền định và ngẫu nhiên",
            "Sự khác nhau giữa CSMA/CD và CSMA/CA",
        ],
    },
    {
        "chunk_id": "tbl-rs232-422-485",
        "type": "table",
        "chapter": "Chương 2: Cơ sở kỹ thuật",
        "section": "2.8.2–2.8.4 Chuẩn truyền dẫn RS-232, RS-422, RS-485 (Bảng 2.2–2.4, trang 85–97)",
        "page_start": 85,
        "page_end": 97,
        "text": (
            "Bảng so sánh thông số điện học RS-232, RS-422 và RS-485 (Bảng 2.2, 2.3, 2.4, trang 86–97):\n"
            "- RS-232 (Bảng 2.2): truyền không đối xứng (so với đất), điểm-điểm, full-duplex (tối thiểu 3 dây TxD, RxD, GND). Logic 0: +3V..+15V; Logic 1: -15V..-3V. Ngưỡng tối đa hở mạch 25V; tốc độ thông dụng 19.2 kBd (30–50m), tối đa >115.2–460 kBd.\n"
            "- RS-422 (Bảng 2.3): chênh lệch đối xứng (A, B), điểm-điểm hoặc điểm-nhiều điểm (1 phát, tối đa 10 thu). Khoảng cách tới 1200 m; V_CM trong [-7V, +7V]; độ nhạy đầu vào ±200 mV; trở kháng đầu vào >= 4 kOhm.\n"
            "- RS-485 (Bảng 2.4): chênh lệch đối xứng, hỗ trợ nhiều điểm (Multi-point, tri-state), dùng phổ biến nhất ở lớp vật lý bus trường. V_CM mở rộng [-7V, +12V]; trở kháng đầu vào >= 12 kOhm; độ nhạy đầu vào ±200 mV (logic 0: +0.2V..+5V, logic 1: -5V..-0.2V ở đầu thu; ±1.5V..±5V ở đầu phát); 32 tải đơn vị (UL) chuẩn; khoảng cách tối đa 1200 m (ở <=100 kbit/s); tốc độ tối đa 10–12 Mbit/s; trở đầu cuối 100–120 Ohm (chỉ đặt ở 2 đầu dây)."
        ),
        "doc2query": [
            "So sánh RS-232, RS-422 và RS-485 về số trạm, khoảng cách, điện áp chế độ chung",
            "Số tải đơn vị và trở đầu cuối của RS-485",
        ],
    },
    {
        "chunk_id": "tbl-mbp-iec1158",
        "type": "table",
        "chapter": "Chương 2: Cơ sở kỹ thuật",
        "section": "2.8.5 Kỹ thuật truyền dẫn MBP theo IEC 1158-2 (Bảng 2.5–2.7, trang 98–100)",
        "page_start": 98,
        "page_end": 100,
        "text": (
            "Bảng thông số MBP (Manchester Coded, Bus-Powered) theo IEC 1158-2 (Bảng 2.5, 2.6, 2.7, trang 98–100):\n"
            "- Chế độ truyền: Đồng bộ; Mã hóa bit: Manchester; Tốc độ truyền cố định: 31,25 kbit/s; Cáp truyền: đôi dây xoắn STP (trở đầu cuối RC 100 Ohm).\n"
            "- Đồng tải nguồn qua bus; dòng cơ sở mỗi thiết bị >= 10 mA; dòng dự trữ FDE 9 mA.\n"
            "- Số trạm tối đa: 32 trong một đoạn (tổng tối đa 126, tối đa 4 bộ lặp).\n"
            "- Bảng 2.6 bộ nguồn chuẩn FISCO: Kiểu I (EEx ia/ib IIC, 13.5V, 110mA, 1.8W, 9 trạm), Kiểu II (EEx ib IIC, 13.5V, 110mA, 1.8W, 9 trạm), Kiểu III (EEx ib IIB, 13.5V, 250mA, 4.2W, 22 trạm), Kiểu IV (Không an toàn riêng, 24V, 500mA, 12W, 32 trạm).\n"
            "- Bảng 2.7 chiều dài cáp tối đa (tiết diện 0.8 mm² / 1.5 mm²): Kiểu I (900m/1000m), Kiểu II (900m/1500m), Kiểu III (400m/500m), Kiểu IV 110mA (1900m/1900m), Kiểu IV 250mA (1300m/1900m), Kiểu IV 500mA (650m/1900m)."
        ),
        "doc2query": [
            "Thông số kỹ thuật truyền dẫn MBP IEC 1158-2 tốc độ, mã hóa, số trạm",
            "Bảng bộ nguồn chuẩn và chiều dài cáp tối đa theo IEC 1158-2",
        ],
    },
    {
        "chunk_id": "tbl-cables-fiber",
        "type": "table",
        "chapter": "Chương 3: Các thành phần hệ thống mạng",
        "section": "3.1 Phương tiện truyền dẫn: Đôi dây xoắn, Cáp đồng trục, Cáp quang (Bảng 3.1–3.2, trang 103–110)",
        "page_start": 103,
        "page_end": 110,
        "text": (
            "Bảng tổng hợp phương tiện truyền dẫn (Chương 3, trang 103–110):\n"
            "- Đôi dây xoắn (Twisted Pair): là loại cáp điện được sử dụng PHỔ BIẾN NHẤT trong các hệ thống bus trường hiện nay nhờ giá thành hợp lý và dễ lắp đặt, nối dây (trang 103, 105). Có 2 kiểu: STP (có lớp che chắn riêng từng đôi + vỏ chung, dùng phổ biến với RS-485, trở kháng đặc tính 120 Ohm, tốc độ 1–10/12 Mbit/s) và UTP (không bọc riêng từng đôi, tốc độ công nghiệp thường hạn chế ~167 kbit/s, 200m).\n"
            "- Cáp đồng trục (Coaxial): lớp lõi Cu, cách ly PE, bọc ngoài Cu, vỏ PVC. Baseband 50 Ohm (truyền dữ liệu) và Broadband 75 Ohm (truyền hình/tín hiệu tương tự). Dùng ở cấp trên (ControlNet, Ethernet).\n"
            "- Cáp quang (Bảng 3.2, trang 108–110): Sợi đa chế độ (MMF — hệ số bước 50/250 µm, 100 MHz, LED/PIN-APD, ~1 Gbit/s·km; hệ số dốc 125 µm, 1 GHz) và Sợi đơn chế độ (SMF — 9/125 µm, 100 GHz, điôt laze/APD, ~100 Gbit/s·km). Sợi chất dẻo tốc độ vài chục–trăm Mbit/s, tối đa 80 m. Cáp quang chỉ hỗ trợ liên kết điểm-điểm (cấu trúc hình sao hoặc mạch vòng tích cực)."
        ),
        "doc2query": [
            "Loại cáp điện nào phổ biến nhất trong các hệ thống bus trường?",
            "So sánh cáp đôi dây xoắn STP, UTP, cáp đồng trục và cáp quang MMF SMF",
        ],
    },
    {
        "chunk_id": "tbl-profibus",
        "type": "table",
        "chapter": "Chương 4: Các hệ thống bus tiêu biểu",
        "section": "4.1 Tổng hợp PROFIBUS (Bảng 4.1–4.4, trang 134–160)",
        "page_start": 134,
        "page_end": 160,
        "text": (
            "Bảng tổng hợp hệ thống PROFIBUS (DIN 19245 / EN 50170 / IEC 61158, trang 134–160):\n"
            "- Kiến trúc OSI: FMS dùng lớp 1, 2 (FDL) và 7 (FMS + LLI); DP và PA dùng lớp 1, 2 (FDL) và giao diện sử dụng (DDLM), bỏ qua lớp 3–6.\n"
            "- Bảng 4.1 chiều dài tối đa 1 đoạn PROFIBUS-DP/FMS (cáp STP loại A, RS-485, NRZ, UART 11 bit parity chẵn, trở kết thúc fail-safe 390-220-390 Ohm): 9.6/19.2/45.45/93.75 kbit/s -> 1200 m; 187.5 kbit/s -> 1000 m; 500 kbit/s -> 400 m; 1500 kbit/s -> 200 m; 3000/6000/12000 kbit/s -> 100 m.\n"
            "- Số trạm: tối đa 32 trạm/đoạn, tối đa 9 bộ lặp (10 đoạn), tổng 126 trạm (địa chỉ 0–126; 127 là broadcast).\n"
            "- Truy nhập bus: Multi-Master (Token Passing giữa Master + Master/Slave với Slave).\n"
            "- Dịch vụ lớp 2 (FDL): SDN (không xác nhận, broadcast/multicast), SDA (có xác nhận), SRD (gửi và yêu cầu đáp ứng), CSRD (tuần hoàn). Khoảng cách Hamming khung FDL: HD = 4 (SD1=10H, SD2=68H, SD3=A2H, SD4=DCH token, ED=16H).\n"
            "- Phiên bản DP: DP-V0 (tuần hoàn, GSD), DP-V1 (không tuần hoàn, EDD/FDT, PROFIsafe), DP-V2 (giao tiếp trực tiếp slave-slave DXB publisher/subscriber, chế độ đẳng thời isochronous, đồng bộ đồng hồ).\n"
            "- PROFIBUS-PA: dùng MBP (IEC 1158-2, 31.25 kbit/s, Manchester) cho môi trường dễ cháy nổ (EEx ia/ib), nối với DP qua DP/PA-Link hoặc Coupler."
        ),
        "doc2query": [
            "Bảng tốc độ truyền và chiều dài tối đa một đoạn PROFIBUS",
            "Sự khác nhau giữa PROFIBUS-FMS, PROFIBUS-DP (V0, V1, V2) và PROFIBUS-PA",
        ],
    },
    {
        "chunk_id": "tbl-can-devicenet-modbus",
        "type": "table",
        "chapter": "Chương 4: Các hệ thống bus tiêu biểu",
        "section": "4.2–4.4 Tổng hợp CAN, DeviceNet và Modbus (Bảng 4.5–4.8, trang 161–192)",
        "page_start": 161,
        "page_end": 192,
        "text": (
            "Bảng tổng hợp CAN, DeviceNet và Modbus (trang 161–192):\n"
            "- CAN (ISO 11898, Bosch/Intel): chỉ định nghĩa lớp 1 và lớp 2 (MAC + LLC). Tốc độ tối đa 1 Mbit/s ở 40 m; 50 kbit/s ở 1000 m; tối đa 64 trạm (đôi dây xoắn); đường nhánh < 0.3 m.\n"
            "  + Truy nhập CSMA/CA phân xử theo bit mã căn cứ (ID nhỏ hơn ưu tiên cao hơn; mức trội bit 0 lấn mức lặn bit 1).\n"
            "  + Định địa chỉ theo ĐỐI TƯỢNG (Object/Message Filtering): CAN 2.0A ID 11 bit, CAN 2.0B ID 29 bit. Vùng dữ liệu 0–8 byte.\n"
            "  + Bảo toàn: CRC 15 bit, nhồi bit sau 5 bit giống nhau liên tiếp, NRZ, tỉ lệ lỗi còn lại < 4.7 * 10^-11.\n"
            "- DeviceNet (Allen-Bradley/ODVA): xây dựng trên CAN (khung chuẩn 11 bit) + lớp ứng dụng hướng đối tượng. Tối đa 64 trạm (MAC-ID 0–63); đường nhánh < 6 m; tốc độ 125/250/500 kbit/s tương ứng đường trục tối đa 500/250/100 m.\n"
            "- Modbus (Modicon): chuẩn lớp 7 (ứng dụng) theo cơ chế Chủ/tớ (Master/Slave), địa chỉ 0–247 (0 là broadcast). Chế độ ASCII (khởi đầu `:`, kết thúc CRLF, kiểm lỗi LRC 8-bit, ký tự 7-bit) và RTU (khoảng lặng 3.5 ký tự, dữ liệu 8-bit, kiểm lỗi CRC 16-bit). Modbus Plus dùng RS-485, tối đa 500 m, 1 Mbit/s, Token-Passing."
        ),
        "doc2query": [
            "Thông số mạng CAN tốc độ, chiều dài, mã căn cứ, bảo toàn dữ liệu",
            "So sánh DeviceNet và Modbus ASCII/RTU/Modbus Plus",
        ],
    },
    {
        "chunk_id": "tbl-interbus-asi-ff",
        "type": "table",
        "chapter": "Chương 4: Các hệ thống bus tiêu biểu",
        "section": "4.5–4.7 Tổng hợp INTERBUS, AS-i và Foundation Fieldbus (Bảng 4.9, trang 193–223)",
        "page_start": 193,
        "page_end": 223,
        "text": (
            "Bảng tổng hợp INTERBUS, AS-i và Foundation Fieldbus (trang 193–223):\n"
            "- INTERBUS (Phoenix Contact): lớp 1, 2 (BLL+PDL) và 7 (PMS). Cấu trúc MẠCH VÒNG tích cực (đường đi và về nằm trong 1 cáp duy nhất), truyền full-duplex; truy nhập TDMA + Master/Slave dùng khung tổng hợp (summation frame / shift register). RS-485 (mã NRZ) tốc độ 500 kbit/s, 400 m giữa 2 trạm, tổng toàn mạng tới 13 km, tối đa 256 trạm.\n"
            "- AS-i (Actuator Sensor Interface): gói gọn trong LỚP 1 (lớp vật lý), truyền đồng tải nguồn 2 dây (24V DC >= 2A), không cần trở đầu cuối. Chiều dài tối đa 100 m (dùng repeater mở rộng); tối đa 31 trạm tớ (tối đa 124 thiết bị cảm biến/chấp hành); tốc độ cố định 167 kbit/s (T_B = 6 us); mã hóa APM (kết hợp Manchester + AFP); chủ/tớ hỏi tuần tự (gọi 14 bit, trả lời 7 bit, chu kỳ tối đa <= 5 ms với 31 trạm).\n"
            "- Foundation Fieldbus H1: lớp 1 (IEC 1158-2, 31.25 kbit/s, Manchester), lớp 2 (DLL) và 7 (FAS + FMS). Điều khiển truy nhập bởi Link Active Scheduler (LAS): lập lịch (Publisher/Subscriber) + không lập lịch (Client/Server dùng Pass Token PT). Bảng 4.9 các loại cáp: A (STP #18 AWG, 1900m), B (đôi xoắn nhiều lõi bọc lót #22 AWG, 1200m), C (#26 AWG không bọc lót, 400m), D (cáp trơn #16 AWG, 200m). Tối đa 32 trạm/đoạn, 4 bộ lặp (9500m, 240 trạm)."
        ),
        "doc2query": [
            "Đặc điểm cấu trúc mạng, tốc độ, mã hóa bit của INTERBUS, AS-i và Foundation Fieldbus",
            "Bảng các loại cáp điện A, B, C, D trong Foundation Fieldbus",
        ],
    },
    {
        "chunk_id": "tbl-ethernet-opc",
        "type": "table",
        "chapter": "Chương 4 & 5",
        "section": "4.8 Ethernet, Fast Ethernet, HSE, Industrial Ethernet & 5.3 IEC 61131-5, OPC (Bảng 4.10–5.2, trang 224–253)",
        "page_start": 224,
        "page_end": 253,
        "text": (
            "Bảng tổng hợp Ethernet, Fast Ethernet, HSE và chuẩn phần mềm (trang 224–253):\n"
            "- Bảng 4.10 Ethernet 10 Mbit/s (mã hóa Manchester, khung MAC tối thiểu 64 byte, dữ liệu 46–1500 byte, CRC 32-bit, CSMA/CD + BEB):\n"
            "  + 10BASE5: cáp đồng trục dầy (500 m/đoạn, 100 trạm, vampire tap).\n"
            "  + 10BASE2: cáp đồng trục mỏng (200 m/đoạn, 30 trạm, BNC chữ T).\n"
            "  + 10BASE-T: đôi dây xoắn (100 m/đoạn, 1024 trạm, cấu trúc vật lý hình sao qua Hub/Switch).\n"
            "  + 10BASE-F: cáp quang (2000 m/đoạn, 1024 trạm).\n"
            "- Bảng 4.11 Fast Ethernet 100 Mbit/s (IEEE 802.3u, thời gian bit 10 ns): 100BASE-T4 (4 đôi xoắn hạng 3, 100 m), 100BASE-TX (2 đôi xoắn hạng 5, mã 4B5B, 100 m), 100BASE-FX (cáp quang đa chế độ, 2000 m). Không hỗ trợ cáp đồng trục.\n"
            "- High Speed Ethernet (HSE): 100 Mbit/s, lớp 1+MAC 802.3, lớp mạng IP, lớp vận chuyển TCP/UDP, hỗ trợ DHCP/SNTP/SNMP, khối chức năng linh hoạt (FFB).\n"
            "- Bảng 4.12 Industrial Ethernet vs Ethernet văn phòng: nhiệt độ 0..+60°C (vs 5..+40°C), nguồn 24 VDC (vs 110/220 VAC), bảng mạch nhiều lớp kháng nhiễu, vỏ công nghiệp.\n"
            "- IEC 61131-5 (Bảng 5.1–5.2): khối chức năng giao tiếp CFB (STATUS, USTATUS, READ, USEND, URCV, WRITE, SEND, RCV, NOTIFY, ALARM, CONNECT).\n"
            "- OPC (OLE for Process Control): dựa trên Microsoft COM/DCOM; gồm OPC-Server, OPC-Group, OPC-Item; hai giao diện Custom Interfaces (C++, hiệu suất cao) và Automation Interface (VB/RAD, chậm hơn 3–4 lần)."
        ),
        "doc2query": [
            "So sánh 10BASE5, 10BASE2, 10BASE-T, 10BASE-F và Fast Ethernet",
            "Kiến trúc HSE, IEC 61131-5 và OPC Custom vs Automation Interface",
        ],
    },
    {
        "chunk_id": "tbl-2-1-mms",
        "type": "table",
        "chapter": "Chương 2: Cơ sở kỹ thuật",
        "section": "Bảng 2.1: Tổng quan các dịch vụ MMS cơ bản (ISO/IEC 9506, trang 53)",
        "page_start": 53,
        "page_end": 53,
        "text": (
            "Bảng 2.1: Tổng quan các dịch vụ MMS cơ bản (ISO/IEC 9506, trang 53):\n"
            "- Environment and General Management Services (Khởi tạo/Kết thúc các quan hệ truyền thông): Initiate, Abort.\n"
            "- VMD Support Services (Thông tin về trạng thái của thiết bị ảo VMD, đặc tính, thông số và đối tượng): Status, UnsolicitedStatus, Identity.\n"
            "- Domain Management Services (Tạo lập, nạp lên/nạp xuống và xóa Domain): InitiateDownloadSequence, DownloadSegment, InitiateUploadSequence, UploadSegment, RequestDomainDownload, RequestDomainUpload.\n"
            "- Program Invocation Management Services (Tạo lập, xóa và kiểm soát Program Invocation): CreateProgramInvocation, Start, Stop, Resume, Reset.\n"
            "- Variable Access Services (Truy nhập các biến của một VMD): Read, Write.\n"
            "- Semaphore Management Services (Đóng bộ hóa việc truy nhập cạnh tranh tài nguyên của VMD): DefineSemaphore, DeleteSemaphore, ReportSemaphoreStatus.\n"
            "- Operator Communication Services (Hỗ trợ giao tiếp với một trạm thao tác): Input, Output.\n"
            "- Event Management Services (Xử lý sự kiện, sự cố): AlterEventConditionMonitoring, EventNotification, AcknowledgeEventNotification.\n"
            "- Journal Management Services (Ghi biên bản các sự kiện và thông tin): InitiateJournal, ReportJournalStatus."
        ),
        "doc2query": [
            "Các nhóm dịch vụ và hàm dịch vụ MMS cơ bản trong Bảng 2.1",
            "Hàm dịch vụ nào dùng để truy nhập biến, Domain, Program Invocation hoặc Semaphore trong MMS?",
        ],
    },
    {
        "chunk_id": "tbl-2-2-2-3-2-4-rs-detail",
        "type": "table",
        "chapter": "Chương 2: Cơ sở kỹ thuật",
        "section": "Bảng 2.2, 2.3, 2.4: Thông số điện học chi tiết RS-232, RS-422, RS-485 (trang 87, 90, 91)",
        "page_start": 87,
        "page_end": 91,
        "text": (
            "Thông số điện học đầy đủ Bảng 2.2 RS-232, Bảng 2.3 RS-422 và Bảng 2.4 RS-485:\n"
            "- Bảng 2.2 RS-232 (trang 87): Điện áp đầu ra hở mạch tối đa 25V; Điện áp đầu ra có tải (3 kOhm <= R_L <= 7 kOhm) tối thiểu 5V, tối đa 15V; Trở kháng đầu ra khi cắt nguồn (-2V <= V_O <= 2V) tối đa 300 Ohm; Dòng ra ngắn mạch tối đa 500 mA; Điện dung tải tối đa 2500 pF; Trở kháng đầu vào (3V <= V_I <= 25V) 3–7 kOhm; Ngưỡng giá trị logic 0 tối đa 3V (3V..15V), ngưỡng logic 1 tối thiểu -3V (-15V..-3V).\n"
            "- Bảng 2.3 RS-422 (trang 90): Điện áp đầu ra hở mạch tối đa ±10V; Điện áp đầu ra có tải (R_T = 100 Ohm) tối thiểu ±2V; Trở kháng đầu ra tối đa 100 Ohm; Dòng ra ngắn mạch tối đa ±150 mA; Thời gian quá độ đầu ra (R_T = 100 Ohm) tối đa 10% T_B; Điện áp chế độ chung đầu ra V_OC (R_T = 100 Ohm) tối đa ±3V; Độ nhạy cảm đầu vào (-7V <= V_CM <= 7V) ±200 mV; Điện áp chế độ chung V_CM từ -7V đến 7V; Trở kháng đầu vào tối thiểu 4 kOhm.\n"
            "- Bảng 2.4 RS-485 (trang 91): Điện áp đầu ra hở mạch ±1,5V..±6V; Điện áp đầu ra có tải (R_LOAD = 54 Ohm) ±1,5V..±5V; Dòng ra ngắn mạch tối đa ±250 mA; Thời gian quá độ đầu ra (R_LOAD = 54 Ohm, C_LOAD = 54 pF) tối đa 30% T_B; Điện áp chế độ chung đầu ra V_OC (R_LOAD = 54 Ohm) từ -1V đến 3V; Độ nhạy cảm đầu vào (-7V <= V_CM <= 12V) ±200 mV; Điện áp chế độ chung V_CM từ -7V đến 12V; Trở kháng đầu vào tối thiểu 12 kOhm."
        ),
        "doc2query": [
            "Thông số điện áp, trở kháng đầu vào, V_CM, độ nhạy đầu vào của RS-232, RS-422, RS-485",
            "Điện dung tải tối đa của RS-232 và điện áp chế độ chung V_OC của RS-485 là bao nhiêu?",
        ],
    },
    {
        "chunk_id": "tbl-3-1-3-2-awg-fiber-detail",
        "type": "table",
        "chapter": "Chương 3: Các thành phần hệ thống mạng",
        "section": "Bảng 3.1 STP theo chuẩn AWG & Bảng 3.2 Các loại sợi thủy tinh (trang 105, 110)",
        "page_start": 105,
        "page_end": 110,
        "text": (
            "Chi tiết Bảng 3.1 (STP theo chuẩn AWG, trang 105) và Bảng 3.2 (Các loại sợi thủy tinh, trang 110):\n"
            "- Bảng 3.1 Cáp STP theo chuẩn AWG (tiết diện mm² / đường kính mm / điện trở Ohm/m):\n"
            "  + AWG 28: 0.08 mm² | 0.32 mm | 0.436 Ohm/m.\n"
            "  + AWG 26: 0.13 mm² | 0.40 mm | 0.280 Ohm/m.\n"
            "  + AWG 24: 0.2 mm² | 0.51 mm | 0.178 Ohm/m.\n"
            "  + AWG 22: 0.32 mm² | 0.64 mm | 0.106 Ohm/m.\n"
            "  + AWG 20: 0.50 mm² | 0.80 mm | 0.070 Ohm/m.\n"
            "- Bảng 3.2 Các loại sợi quang thủy tinh (trang 110):\n"
            "  + Sợi đa chế độ (MMF) hệ số bước (Step Index): đường kính trong 50 µm, đường kính ngoài 250 µm, độ suy giảm 1 dB/100m ở tần số 100 MHz, bộ phát/thu LED / Điôt PIN hoặc APD, tốc độ*khoảng cách ~1 Gbit/s*km, giá thành Cao.\n"
            "  + Sợi đa chế độ (MMF) hệ số dốc (Gradient Index): đường kính ngoài 125 µm, độ suy giảm 1 dB/100m ở tần số 1 GHz, bộ phát/thu LED / Điôt PIN hoặc APD, tốc độ*khoảng cách ~1 Gbit/s*km, giá thành Cao.\n"
            "  + Sợi đơn chế độ (SMF): đường kính trong 9 µm, đường kính ngoài 125 µm, độ suy giảm 1 dB/100m ở tần số 100 GHz, bộ phát/thu Điôt laze / APD, tốc độ*khoảng cách ~100 Gbit/s*km, giá thành Thấp."
        ),
        "doc2query": [
            "Bảng 3.1 thông số tiết diện, đường kính, điện trở cáp STP AWG 20 22 24 26 28",
            "Bảng 3.2 thông số sợi quang đa chế độ hệ số bước, hệ số dốc và sợi đơn chế độ",
        ],
    },
    {
        "chunk_id": "tbl-4-3-4-4-profibus-fms",
        "type": "table",
        "chapter": "Chương 4: Các hệ thống bus tiêu biểu",
        "section": "Bảng 4.3 Kiểu dữ liệu FMS & Bảng 4.4 Toàn bộ các dịch vụ FMS (trang 147, 149–150)",
        "page_start": 147,
        "page_end": 150,
        "text": (
            "Chi tiết Bảng 4.3 (Kiểu dữ liệu chuẩn FMS, trang 147) và Bảng 4.4 (Tóm tắt các dịch vụ FMS, trang 149–150):\n"
            "- Bảng 4.3 (14 kiểu dữ liệu chuẩn trong FMS): 1 Boolean (1 byte), 2 Integer8 (1 byte), 3 Integer16 (2 byte), 4 Integer32 (4 byte), 5 Unsigned8 (1 byte), 6 Unsigned16 (2 byte), 7 Unsigned32 (4 byte), 8 Floating Point (4 byte, IEEE), 9 Visible String (N byte), 10 Octet String (N byte), 11 Date (7 byte), 12 Time of Day (4 hoặc 6 byte), 13 Time Difference (4 hoặc 6 byte), 14 Bit String (N byte).\n"
            "- Bảng 4.4 (7 nhóm hàm dịch vụ PROFIBUS-FMS):\n"
            "  + Context Management: Initiate (khởi tạo nối), Abort (ngắt nối), Reject (bác bỏ dịch vụ/PDU không hợp lệ).\n"
            "  + VFD-Support: Status, UnsolicitedStatus, Identity.\n"
            "  + Object List Management: GetOD, InitiatePutOD, PutOD, TerminatePutOD.\n"
            "  + Domain Management: InitiateDownloadSequence, DownloadSegment, TerminateDownloadSequence, RequestDomainDownload, InitiateUploadSequence, UploadSegment, TerminateUploadSequence, RequestDomainUpload.\n"
            "  + Program Invocation: CreateProgramInvocation, DeleteProgramInvocation, Start, Stop, Resume, Reset, Kill.\n"
            "  + Variable Access: Read, Write, ReadWithType, WriteWithType, PhysRead, PhysWrite, InformationReport, InformationReportWithType, DefineVariableList, DeleteVariableList.\n"
            "  + Event Management: EventNotification, EventNotificationWithType, AcknowledgeEventNotification, AlterEventConditionMonitoring."
        ),
        "doc2query": [
            "Các kiểu dữ liệu chuẩn trong PROFIBUS-FMS theo Bảng 4.3",
            "Các hàm dịch vụ trong PROFIBUS-FMS theo Bảng 4.4 (GetOD, PhysRead, InformationReport, Kill)",
        ],
    },
    {
        "chunk_id": "tbl-4-5-4-6-4-7-devicenet-detail",
        "type": "table",
        "chapter": "Chương 4: Các hệ thống bus tiêu biểu",
        "section": "Bảng 4.5, 4.6, 4.7: Mã căn cứ & 19 dịch vụ thông báo hiện của DeviceNet (trang 178–180)",
        "page_start": 178,
        "page_end": 180,
        "text": (
            "Chi tiết Bảng 4.5, 4.6, 4.7 về DeviceNet (trang 178–180):\n"
            "- Bảng 4.5 Cấu trúc mã căn cứ 11-bit CAN trong DeviceNet: Nhóm 1 (000–3FF, bit 10=0); Nhóm 2 (400–5FF, bit 10..9=10); Nhóm 3 (600–7BF, bit 10..9=11); Nhóm 4 (70C–7EF, bit 10..6=11111); Không hợp lệ (7F0–7FF).\n"
            "- Bảng 4.6 Predefined Master/Slave Connection Set (Nhóm 1 & Nhóm 2): 0/1101 thay đổi trạng thái I/O hoặc tuần hoàn của slave; 0/1110 đáp ứng quét bit I/O của slave; 0/1111 đáp ứng hỏi tuần tự I/O hoặc xác nhận COS của slave; Nhóm 2 ID 000 quét bit I/O của master; 011 đáp ứng rõ ràng/không nối; 100 yêu cầu rõ ràng đọc/ghi thuộc tính; 101 lệnh hỏi tuần tự I/O của master; 110 cấp phát/giải phóng đường nối; 111 kiểm tra trùng lặp địa chỉ MAC-ID.\n"
            "- Bảng 4.7 Toàn bộ 19 dịch vụ thông báo hiện (Explicit Messaging Services) của DeviceNet: Get_Attributes_All, Set_Attributes_All, Get_Attributes_Single, Set_Attributes_Single, Reset, Start, Stop, Create, Delete, Apply_Attributes, Find_Next_Object_Instance, Error Response, Save, Restore, No Operation (NOP), Get_Member, Set_Member, Insert_Member, Remove_Member."
        ),
        "doc2query": [
            "Bảng 4.7 các dịch vụ thông báo hiện Explicit Messaging Services của DeviceNet",
            "Cấu trúc mã căn cứ 11 bit của DeviceNet theo Bảng 4.5 và Bảng 4.6",
        ],
    },
    {
        "chunk_id": "tbl-4-8-modbus-funcs",
        "type": "table",
        "chapter": "Chương 4: Các hệ thống bus tiêu biểu",
        "section": "Bảng 4.8: Các hàm Modbus được các bộ điều khiển Modicon hỗ trợ (trang 189)",
        "page_start": 189,
        "page_end": 189,
        "text": (
            "Bảng 4.8: Toàn bộ 24 mã hàm Modbus được các bộ điều khiển Modicon hỗ trợ (trang 189):\n"
            "- 01: Read Coil Status | 02: Read Input Status | 03: Read Holding Registers | 04: Read Input Registers\n"
            "- 05: Force Single Coil | 06: Preset Single Register | 07: Read Exception Status | 08: Diagnostics\n"
            "- 09: Program 484 | 10: Poll 484 | 11: Fetch Comm. Event Ctr. | 12: Fetch Comm. Event Log\n"
            "- 13: Program Controller | 14: Poll Controller | 15: Force Multiple Coils | 16: Preset Multiple Registers\n"
            "- 17: Report Slave ID | 18: Program 884/M84 | 19: Reset Comm. Link | 20: Read General Reference\n"
            "- 21: Write General Reference | 22: Mask Write 4X Register (chỉ 984-785) | 23: Read/Write 4X Registers (chỉ 984-785) | 24: Read FIFO Queue (chỉ 984-785)."
        ),
        "doc2query": [
            "Mã hàm 01 02 03 04 05 06 15 16 trong Modbus tương ứng với chức năng gì?",
            "Bảng 4.8 danh sách 24 mã hàm Modbus",
        ],
    },
    {
        "chunk_id": "tbl-4-12-ie-vs-eth",
        "type": "table",
        "chapter": "Chương 4: Các hệ thống bus tiêu biểu",
        "section": "Bảng 4.12: So sánh tính năng sản phẩm Industrial Ethernet và Ethernet văn phòng (trang 237)",
        "page_start": 237,
        "page_end": 237,
        "text": (
            "Bảng 4.12: So sánh tính năng sản phẩm Industrial Ethernet (của Synergetic: Hubs, Routers, NICs) và Ethernet văn phòng (trang 237):\n"
            "- Nhiệt độ làm việc: Industrial Ethernet 0°C .. +60°C | Ethernet văn phòng 5°C .. +40°C.\n"
            "- Chống cháy (UL): Industrial Ethernet Có (X) | Văn phòng tùy theo sản phẩm.\n"
            "- Bảng mạch nhiều lớp (kháng nhiễu): Industrial Ethernet Có | Văn phòng Không.\n"
            "- Kiểu bộ nối: Industrial Ethernet DB-9 vặn ốc, RJ-45, quang | Văn phòng RJ-45.\n"
            "- Dự phòng (tích hợp): Industrial Ethernet Có (Hubs, Routers) | Văn phòng Không.\n"
            "- Vỏ hộp công nghiệp: Industrial Ethernet Có (Hubs, Routers) | Văn phòng Không.\n"
            "- Nguồn: Industrial Ethernet 24 VDC (Hubs, Routers) | Văn phòng 110/220 VAC."
        ),
        "doc2query": [
            "So sánh Industrial Ethernet và Ethernet văn phòng theo Bảng 4.12",
            "Nhiệt độ làm việc, nguồn cấp, kiểu bộ nối của Industrial Ethernet là gì?",
        ],
    },
    {
        "chunk_id": "tbl-5-1-5-2-iec61131",
        "type": "table",
        "chapter": "Chương 5: Một số vấn đề trong tích hợp hệ thống",
        "section": "Bảng 5.1 & 5.2: Dịch vụ giao tiếp cho PLC và các khối chức năng giao tiếp CFB theo IEC 61131-5 (trang 247–248)",
        "page_start": 247,
        "page_end": 248,
        "text": (
            "Bảng 5.1 (Các dịch vụ giao tiếp cho PLC, trang 247) và Bảng 5.2 (Các khối chức năng giao tiếp CFB, trang 248) theo IEC 61131-5:\n"
            "- Bảng 5.1 Dịch vụ giao tiếp cho PLC:\n"
            "  1. Kiểm tra thiết bị (PLC yêu cầu X, PLC đáp ứng X, CFB X)\n"
            "  2. Thu thập dữ liệu (yêu cầu X, đáp ứng X, CFB X)\n"
            "  3. Điều khiển (yêu cầu X, đáp ứng X, CFB X)\n"
            "  4. Đồng bộ hóa giữa các chương trình ứng dụng (yêu cầu X, đáp ứng X, CFB X)\n"
            "  5. Báo động (PLC yêu cầu X, PLC đáp ứng 0, CFB X)\n"
            "  6. Thực hiện chương trình và điều khiển vào/ra (PLC yêu cầu 0, PLC đáp ứng X, CFB 0)\n"
            "  7. Truyền nạp chương trình ứng dụng (PLC yêu cầu 0, PLC đáp ứng X, CFB 0)\n"
            "  8. Quản lý nối (yêu cầu X, đáp ứng X, CFB X)\n"
            "- Bảng 5.2 Tên các khối chức năng giao tiếp (CFB):\n"
            "  1. Định địa chỉ các biến từ xa: REMOTE_VAR\n"
            "  2. Kiểm tra thiết bị: STATUS, USTATUS\n"
            "  4. Thu thập dữ liệu kiểu hỏi tuần tự: READ\n"
            "  5. Thu thập dữ liệu kiểu lập trình: USEND, URCV\n"
            "  6. Điều khiển tham số: WRITE\n"
            "  7. Điều khiển liên động: SEND, RCV\n"
            "  8. Báo động được lập trình: NOTIFY, ALARM\n"
            "  9. Quản lý nối: CONNECT\n"
            "  (Lưu ý: các khối chức năng UXXX như USTATUS, USEND, URCV thể hiện các dịch vụ không cần yêu cầu - unsolicited services)."
        ),
        "doc2query": [
            "Bảng 5.2 các khối chức năng giao tiếp CFB trong IEC 61131-5 (REMOTE_VAR, STATUS, READ, USEND, URCV, WRITE, SEND, RCV, NOTIFY, ALARM, CONNECT)",
            "Các khối chức năng UXXX trong IEC 61131-5 thể hiện dịch vụ gì?",
        ],
    },
]

FIGURE_CORRECTIONS: Dict[str, Dict[str, Any]] = {
    "fig-020-1": {
        "text": (
            "Hình 1.2: Mô hình phân cấp chức năng công ty sản xuất công nghiệp (trang 5).\n"
            "Sơ đồ hình tháp gồm 5 cấp chức năng (cột trái, từ dưới lên trên): (1) Chấp hành -> (2) Điều khiển -> (3) Điều khiển giám sát -> (4) Điều hành sản xuất -> (5) Quản lý công ty.\n"
            "Tương ứng bên phải là 4 cấp mạng truyền thông công nghiệp (từ dưới lên trên): (1) Bus trường / Bus thiết bị / Bus cảm biến-chấp hành -> (2) Bus hệ thống / Bus quá trình / Bus điều khiển -> (3) Mạng xí nghiệp -> (4) Mạng công ty."
        ),
        "labels": ["Quản lý công ty", "Điều hành sản xuất", "Điều khiển giám sát", "Điều khiển", "Chấp hành", "Mạng công ty", "Mạng xí nghiệp", "Bus hệ thống", "Bus trường"],
    },
    "fig-038-1": {
        "text": (
            "Hình 2.7: Truyền simplex, half-duplex và duplex (trang 23).\n"
            "a) Simplex: truyền 1 chiều từ Bộ phát -> Bộ thu (dãy bit 10110101).\n"
            "b) Half-duplex: truyền 2 chiều gián đoạn (luân phiên trên cùng 1 đường truyền) giữa hai Bộ thu phát.\n"
            "c) Duplex (full-duplex): truyền 2 chiều đồng thời qua 2 đường truyền riêng biệt giữa hai Bộ thu phát (10110101 và 10101010)."
        ),
        "labels": ["Simplex", "Half-duplex", "Duplex", "Bộ phát", "Bộ thu", "Bộ thu phát"],
    },
    "fig-043-1": {
        "text": (
            "Hình 2.8: Các cấu trúc dạng bus (trang 28).\n"
            "Minh họa 3 kiểu cấu hình của cấu trúc bus: a) daisy-chain (các trạm nối tiếp trực tiếp qua các đoạn dây dẫn, không qua nhánh phụ); "
            "b) trunk-line/drop-line (đường trục trunk-line nối các trạm qua các đường nhánh drop-line); "
            "c) mạch vòng không tích cực (đường trục trunk-line được khép kín vòng)."
        ),
        "labels": ["daisy-chain", "trunk-line", "drop-line", "mạch vòng không tích cực"],
    },
    "fig-045-1": {
        "text": (
            "Hình 2.9: Cấu trúc mạch vòng (trang 30).\n"
            "Gồm 2 kiểu: a) Không có điều khiển trung tâm (tất cả trạm bình đẳng, truyền tín hiệu theo một chiều vòng tròn); "
            "b) Có điều khiển trung tâm (có trạm chủ Master ở trên cùng kiểm soát việc truy nhập đường dẫn)."
        ),
        "labels": ["Master", "Không có điều khiển trung tâm", "Có điều khiển trung tâm"],
    },
    "fig-047-1": {
        "text": (
            "Hình 2.12: Cấu trúc hình sao (trang 32).\n"
            "Sơ đồ mạng có 1 trạm trung tâm (đánh dấu *) ở chính giữa nối điểm-điểm tỏa ra với 6 trạm xung quanh."
        ),
        "labels": ["Cấu trúc hình sao", "trạm trung tâm"],
    },
    "fig-048-1": {
        "text": (
            "Hình 2.13: Cấu trúc cây (trang 33).\n"
            "Kết hợp nhiều mạng con theo cấu trúc phân cấp đường dẫn: trên đường trục chính có bộ nối, bộ lặp, bộ nối sao (rẽ nhánh hình sao) và bộ nối vòng (rẽ nhánh mạch vòng)."
        ),
        "labels": ["bộ nối", "bộ lặp", "bộ nối sao", "bộ nối vòng"],
    },
    "fig-056-1": {
        "text": (
            "Hình 2.16: Mô hình qui chiếu ISO/OSI (trang 41).\n"
            "Gồm 7 lớp từ trên xuống dưới giữa Bên gửi và Bên nhận (qua Môi trường truyền thông ở đáy): "
            "7 Application (Lớp ứng dụng), 6 Presentation (Lớp biểu diễn dữ liệu), 5 Session (Lớp kiểm soát nối), "
            "4 Transport (Lớp vận chuyển), 3 Network (Lớp mạng), 2 Data Link (Lớp liên kết dữ liệu), 1 Physical (Lớp vật lý). "
            "Mũi tên nét liền chỉ đường đi thực của dữ liệu; mũi tên gạch chấm chỉ quan hệ giao tiếp logic giữa các lớp tương đương."
        ),
        "labels": ["Application", "Presentation", "Session", "Transport", "Network", "Data Link", "Physical", "OSI"],
    },
    "fig-064-1": {
        "text": (
            "Hình 2.18: So sánh TCP/IP với OSI (trang 49).\n"
            "Bảng đối chiếu 7 lớp OSI (trái) với 5 lớp TCP/IP (phải):\n"
            "- Lớp ứng dụng TCP/IP (tương ứng Lớp ứng dụng + Lớp biểu diễn dữ liệu + Lớp kiểm soát nối của OSI): chứa TELNET, FTP, SNMP, DNS, SMTP.\n"
            "- Lớp vận chuyển TCP/IP (tương ứng Lớp vận chuyển OSI): chứa TCP, UDP.\n"
            "- Lớp Internet TCP/IP (tương ứng Lớp mạng OSI): chứa ICMP, IP, ARP, RARP.\n"
            "- Lớp truy nhập mạng TCP/IP (tương ứng Lớp liên kết dữ liệu OSI).\n"
            "- Lớp vật lý TCP/IP (tương ứng Lớp vật lý OSI)."
        ),
        "labels": ["OSI", "TCP/IP", "TELNET", "FTP", "SNMP", "DNS", "SMTP", "TCP", "UDP", "ICMP", "IP", "ARP", "RARP"],
    },
    "fig-071-1": {
        "text": (
            "Hình 2.19: Phân loại các phương pháp truy nhập bus (trang 56).\n"
            "Sơ đồ cây phân làm 2 nhánh lớn: (1) Truy nhập tiền định -> Kiểm soát tập trung (Master/Slave, TDMA) và Kiểm soát phân tán (Token Passing); "
            "(2) Truy nhập ngẫu nhiên -> Nhận biết xung đột (CSMA/CD) và Tránh xung đột (CSMA/CA)."
        ),
        "labels": ["Truy nhập tiền định", "Truy nhập ngẫu nhiên", "Master/Slave", "TDMA", "Token Passing", "CSMA/CD", "CSMA/CA"],
    },
    "fig-075-1": {
        "text": (
            "Hình 2.23: Hai dạng của phương pháp Token Passing (trang 60).\n"
            "Bên trái: Token Ring (6 trạm nối thành vòng tròn vật lý, chuyển Token tuần tự quanh vòng Trạm 1 -> 2 -> 3 -> 6 -> 5 -> 4 -> 1).\n"
            "Bên phải: Token Bus (6 trạm nối chung một đường dẫn bus thẳng, nhưng chuyển Token theo một mạch vòng logic qua mũi tên vòng từ Trạm 1 -> 2 -> 6 -> 5 -> 4 -> 3 -> 1)."
        ),
        "labels": ["Token Ring", "Token Bus", "Token Passing"],
    },
    "fig-078-1": {
        "text": (
            "Hình 2.25: Minh họa phương pháp CSMA/CD (trang 63).\n"
            "4 bước giữa các trạm A, B, C trên bus: 1. carrier sense (A và C cùng nghe đường dẫn rỗi); 2. multiple access (A gửi trước, C không biết nên cũng gửi); "
            "3. collision (xung đột xảy ra gần C); 4. detection (A và C đều phát hiện xung đột, hủy bỏ bức điện, chờ một thời gian ngẫu nhiên rồi lặp lại)."
        ),
        "labels": ["carrier sense", "multiple access", "collision", "detection", "CSMA/CD"],
    },
    "fig-080-1": {
        "text": (
            "Hình 2.26: Minh họa phương pháp CSMA/CA (trang 65).\n"
            "Hai trạm cùng phát: T1 = 0 1 0* 0 1 (R1 nghe lại 0 1 0 0 1) và T2 = 0 1 1* (R2 nghe lại 0 1 0). "
            "Tại bit thứ 3, mức tín hiệu của bit 0 (T1) lấn át bit 1 (T2), nên T1 tiếp tục phát tiếp còn T2 phát hiện lỗi và ngừng phát ngay."
        ),
        "labels": ["CSMA/CA", "T1", "R1", "T2", "R2", "Mức tín hiệu lấn át", "ngừng phát"],
    },
    "fig-093-1": {
        "text": (
            "Hình 2.27: Mã hóa bit NRZ và RZ (trang 78) cho chuỗi bit 0 1 1 0 1 0 0 1.\n"
            "Bên trái (NRZ - Non-Return To Zero): bit 1 ứng với mức tín hiệu cao, bit 0 ứng với mức tín hiệu thấp giữ nguyên trong suốt cả chu kỳ bit.\n"
            "Bên phải (RZ - Return To Zero): bit 1 ứng với mức tín hiệu cao chỉ trong nửa đầu chu kỳ bit T rồi quay về mức thấp, bit 0 ứng với mức thấp trong suốt chu kỳ bit."
        ),
        "labels": ["NRZ", "RZ", "0 1 1 0 1 0 0 1"],
    },
    "fig-094-1": {
        "text": (
            "Hình 2.28: Mã hóa bit Manchester-II và AFP (trang 79) cho chuỗi bit 0 1 1 0 1 0 0 1.\n"
            "Bên trái (Manchester-II): bit 1 ứng với sườn xuống, bit 0 ứng với sườn lên của xung ở giữa chu kỳ bit.\n"
            "Bên phải (AFP - Alternate Flanked Pulse): mỗi lần thay đổi giữa 0 và 1 được đánh dấu bằng một xung xoay chiều hình sin (0->1 sườn lên, 1->0 sườn xuống), khi bit lặp lại giữ nguyên đường bằng."
        ),
        "labels": ["Manchester-II", "AFP", "sườn lên", "sườn xuống"],
    },
    "fig-095-1": {
        "text": (
            "Hình 2.29: Mã hóa dịch tần số FSK (Frequency Shift Keying, trang 80) cho chuỗi bit 0 1 1 0 1 0 0 1.\n"
            "Biểu diễn bit 0 và 1 bằng sóng hình sin với hai tần số khác nhau: "
            "trong mỗi ô bit, đoạn ứng với bit 0 có tần số CAO hơn (sóng dày hơn, 2 chu kỳ đầy trong 1 nhịp bit), "
            "còn đoạn ứng với bit 1 có tần số THẤP hơn (sóng thưa hơn, 1 chu kỳ trong 1 nhịp bit)."
        ),
        "labels": ["FSK", "0 1 1 0 1 0 0 1", "tần số cao", "tần số thấp"],
    },
    "fig-120-1": {
        "text": (
            "Hình 3.3: Hai kiểu cáp đôi dây xoắn - STP và UTP (trang 105).\n"
            "Mặt cắt 2 loại cáp 2 đôi (4 lõi): a) STP (Shielded Twisted Pair) có vỏ bọc chung bên ngoài và có thêm lớp bọc che chắn riêng bao quanh từng đôi dây; "
            "b) UTP (Unshielded Twisted Pair) chỉ có vỏ bọc chung bên ngoài, không có lớp che chắn riêng từng đôi."
        ),
        "labels": ["STP", "UTP", "đôi dây xoắn"],
    },
    "fig-121-1": {
        "text": (
            "Hình 3.4: Cáp đôi dây xoắn STP (Siemens) (trang 106).\n"
            "Ảnh chụp sản phẩm cáp đôi dây xoắn có lớp lưới bện và lá chắn kim loại bọc ngoài của hãng Siemens (SIEMENS SINEC L2), dùng trong mạng MPI và PROFIBUS."
        ),
        "labels": ["STP", "Siemens", "SIEMENS SINEC L2", "PROFIBUS"],
    },
    "fig-121-2": {
        "text": (
            "Hình 3.5: Cấu tạo cáp đồng trục (trang 106).\n"
            "Mặt cắt tròn gồm 4 lớp đồng tâm từ trong ra ngoài: Dây dẫn lõi (Cu) ở tâm -> Lớp cách ly (PE) -> Lớp dẫn ngoài (Cu) -> Vỏ bọc (PVC) ở ngoài cùng."
        ),
        "labels": ["Vỏ bọc (PVC)", "Lớp dẫn ngoài (Cu)", "Lớp cách ly (PE)", "Dây dẫn lõi (Cu)", "cáp đồng trục"],
    },
    "fig-142-1": {
        "text": (
            "Hình 3.23: Repeater trong mô hình OSI (trang 127).\n"
            "Bộ lặp Repeater chỉ hoạt động ở Lớp 1 (Lớp vật lý) để sao chép, khuếch đại và hồi phục tín hiệu nối hai đoạn mạng giống nhau hoàn toàn về mọi lớp (VD: Profibus segment 1 và Profibus segment 2)."
        ),
        "labels": ["Repeater", "Lớp 1", "Profibus segment 1", "Profibus segment 2", "OSI"],
    },
    "fig-143-1": {
        "text": (
            "Hình 3.24: Bridge trong mô hình OSI (trang 128).\n"
            "Cầu nối Bridge hoạt động dựa trên lớp con LLC (phần trên của Lớp 2), gồm hai nhánh lớp MAC + Lớp 1 riêng biệt để liên kết các mạng con có môi trường hoặc phương pháp truy nhập bus khác nhau (VD: Token Bus và Ethernet)."
        ),
        "labels": ["Bridge", "LLC", "MAC", "Lớp 2", "Token Bus", "Ethernet"],
    },
    "fig-144-1": {
        "text": (
            "Hình 3.25: Router trong mô hình OSI (trang 129).\n"
            "Router liên kết hai mạng dựa trên Lớp 3 (Lớp mạng), sử dụng hai ngăn Lớp 1 và Lớp 2 riêng biệt cho hai mạng khác nhau (VD: Token Ring và X.25) và thực hiện tìm đường đi tối ưu (routing)."
        ),
        "labels": ["Router", "Lớp 3", "Token Ring", "X.25", "OSI"],
    },
    "fig-145-1": {
        "text": (
            "Hình 3.26: Gateway trong mô hình OSI (trang 130).\n"
            "Gateway liên kết hai hệ thống mạng hoàn toàn khác nhau ở Lớp 7 (Lớp ứng dụng), có hai ngăn Lớp 1–6 riêng biệt cho hai phía (VD: Profibus và Interbus-S) để chuyển đổi giao thức cấp cao."
        ),
        "labels": ["Gateway", "Lớp 7", "Profibus", "Interbus-S", "OSI"],
    },
    "fig-147-1": {
        "text": (
            "Hình 3.28: Nguyên tắc làm việc của bộ chia (HUB) và bộ chuyển mạch (SWITCH) (trang 132).\n"
            "Mỗi thiết bị có 6 cổng (1 đến 6):\n"
            "- Bên trái (HUB): thông tin đi vào từ cổng 2 được phân chia và phát đồng loạt ra TẤT CẢ các cổng còn lại (1, 3, 4, 5, 6).\n"
            "- Bên phải (SWITCH): thông tin đi vào từ cổng 2 chỉ được chuyển tiếp duy nhất ra cổng tương ứng với trạm đích là cổng 4 (hạn chế xung đột)."
        ),
        "labels": ["HUB", "SWITCH", "cổng 2", "cổng 4"],
    },
    "fig-150-1": {
        "text": (
            "Hình 4.1: Kiến trúc giao thức của PROFIBUS (trang 135).\n"
            "So sánh 3 loại giao thức PROFIBUS-FMS, PROFIBUS-DP và PROFIBUS-PA:\n"
            "- Cả ba đều KHÔNG thể hiện Lớp 3–6 và dùng chung Lớp 2 là Fieldbus Data Link (FDL).\n"
            "- PROFIBUS-FMS thực hiện Lớp 7 (Fieldbus Message Specification - FMS) và FMS-Profiles tại Giao diện sử dụng; Lớp 1 dùng RS-485/RS-485IS/Cáp quang.\n"
            "- PROFIBUS-DP và PROFIBUS-PA bỏ qua cả Lớp 7, sử dụng Các chức năng DP cơ sở / mở rộng và DP-Profiles / PA-Profiles tại Giao diện sử dụng.\n"
            "- Lớp 1 của DP dùng RS-485/RS-485IS/Cáp quang, còn Lớp 1 của PA dùng MBP (IEC 1158-2)."
        ),
        "labels": ["PROFIBUS-FMS", "PROFIBUS-DP", "PROFIBUS-PA", "FDL", "RS-485", "MBP"],
    },
    "fig-224-1": {
        "text": (
            "Hình 4.31: Mã hóa đường truyền AS-i sử dụng phương pháp APM (trang 209) cho dãy bit 0 0 1 0.\n"
            "Bên gửi: chuyển dãy bit sang mã Manchester -> tạo dòng phát (0..60 mA) -> tạo tín hiệu điện áp xung hình sin ±2V trên đường truyền (mỗi sườn lên của dòng tạo 1 xung điện áp âm, mỗi sườn xuống của dòng tạo 1 xung điện áp dương).\n"
            "Bên nhận: phát hiện chuỗi xung âm và xung dương để tái tạo lại chính xác dãy bit 0 0 1 0."
        ),
        "labels": ["AS-i", "APM", "Manchester", "60mA", "+2V", "-2V"],
    },
}

EXTRA_GLOSSARY_TERMS: List[str] = [
    "MCN",
    "OSI",
    "ISO 7498",
    "TCP/IP",
    "FTP",
    "TELNET",
    "SMTP",
    "SNMP",
    "DNS",
    "UDP",
    "ICMP",
    "ARP",
    "RARP",
    "MMS",
    "ISO/IEC 9506",
    "VMD",
    "VFD",
    "FDL",
    "FMS",
    "LLI",
    "HDLC",
    "UART",
    "TDMA",
    "FDDI",
    "ATM",
    "IPX/SPX",
    "Token Ring",
    "Token Bus",
    "IEEE 802.3",
    "IEEE 802.4",
    "IEEE 802.5",
    "10BASE-F",
    "100BASE-T4",
    "100BASE-FX",
    "HSE",
    "High Speed Ethernet",
    "Industrial Ethernet",
    "MBP",
    "IEC 1158-2",
    "IEC 61158",
    "IEC 61131-5",
    "FISCO",
    "OPC",
    "DCOM",
    "COM",
    "CORBA",
    "INTERBUS",
    "WorldFIP",
    "ControlNet",
    "P-NET",
    "Bitbus",
    "LonWorks",
    "EIB",
    "ISO 11898",
    "CAN 2.0A",
    "CAN 2.0B",
    "AFP",
    "APM",
    "FSK",
    "RZ",
    "NRZ",
    "Manchester",
    "Hamming",
    "MTBF",
    "STP",
    "UTP",
    "SMF",
    "MMF",
    "LAS",
    "VCR",
    "BEB",
    "Binary Exponential Backoff",
    "LRC",
    "FCS",
    "DPM1",
    "DPM2",
    "GSD",
    "SYNC",
    "FREEZE",
    "DXB",
    "SDN",
    "SDA",
    "SRD",
    "CSRD",
    "Polyethylen",
    "Read Holding Registers",
    "Get_Attributes_Single",
    "REMOTE_VAR",
    "USEND",
    "URCV",
    "EventNotification",
    "Program Invocation",
    "Explicit Messaging",
    "Predefined Master/Slave",
]

EXTRA_SYNONYMS: Dict[str, List[str]] = {
    "bus trường": ["fieldbus", "bus thiết bị", "bus cảm biến", "chấp hành"],
    "bus hệ thống": ["system bus", "bus quá trình", "bus điều khiển"],
    "mạng công ty": ["Fast Ethernet", "FDDI", "ATM"],
    "mạng xí nghiệp": ["Ethernet", "Token-Ring", "TCP/IP", "IPX/SPX"],
    "thời gian bit": ["chu kỳ bit", "TB", "T_B", "1/v"],
    "thời gian lan truyền": ["TS", "T_S", "Polyethylen", "200.000.000"],
    "khoảng cách hamming": ["Hamming Distance", "HD", "parity bit", "chẵn lẻ"],
    "bit chẵn lẻ": ["parity bit", "1 chiều", "2 chiều", "HD"],
    "đôi dây xoắn": ["twisted pair", "STP", "UTP", "phổ biến nhất", "10BASE-T"],
    "lớp ứng dụng": ["Application layer", "FTP", "TELNET", "SMTP", "SNMP", "DNS"],
    "lớp internet": ["Network layer", "IP", "ICMP", "ARP", "RARP"],
    "định lý shannon": ["Shannon", "H log2", "S/N", "tỉ lệ tín hiệu nhiễu"],
    "định lý nyquist": ["Nyquist", "2H log2"],
    "sợi đơn chế độ": ["SMF", "Single-Mode Fiber", "9 µm", "100GHz"],
    "sợi đa chế độ": ["MMF", "Multimode Fiber"],
    "trở đầu cuối": ["terminating resistance", "điện trở kết thúc", "120 Ohm", "100 Ohm"],
    "môi trường truyền dẫn": ["phương tiện truyền dẫn", "băng thông", "lắp đặt"],
    "chi phí": ["giá thành"],
    "kháng nhiễu": ["bền vững", "nhiễu"],
}


def clean_text_ocr(text: str) -> str:
    if not text:
        return text
    out = text
    for old, new in EXACT_OCR_REPLACEMENTS:
        out = out.replace(old, new)
    out = _VA_OCR_RE.sub("và", out)
    out = _DA_OCR_RE.sub(r"đã \1", out)
    out = _BULLET_CORRUPT_RE.sub("- ", out)
    # Restore clipped start of chunk p-019-02 from page 4
    if out.startswith("“ sự cố của các thiết bị"):
        out = (
            "Đơn giản hóa/tiện lợi hóa việc tham số hóa, chẩn đoán, định vị lỗi, "
            + out.lstrip("“ ").strip()
        )
    return out


def _trailing_incomplete_fragment(text: str) -> str:
    """Return trailing unfinished sentence fragment after the last sentence terminator."""
    s = text.rstrip()
    if not s or s[-1] in ".?!":
        return ""
    last_break = -1
    for m in re.finditer(r"(?:[.?!]\s+|\n\n)", s):
        last_break = m.end()
    frag = s[last_break:].strip() if last_break >= 0 else s
    if not frag or len(frag) > 320:
        return ""
    return frag


def _first_sentence_completion(text: str) -> str:
    """Return opening clause up to the first sentence end or paragraph break."""
    s = text.lstrip()
    if not s:
        return ""
    m = re.search(r"(?:[.?!](?=\s|$)|\n\n)", s)
    comp = s[: m.end()].strip() if m else s.strip()
    if len(comp) > 320:
        return ""
    return comp


def heal_mid_sentence_boundaries(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Idempotently mend sentences split across adjacent same-chapter text chunks."""
    orig_texts = [str(c.get("text", "")) for c in chunks]
    new_texts = list(orig_texts)
    healed_before_append = list(orig_texts)

    text_indices = [i for i, c in enumerate(chunks) if c.get("type", "text") == "text"]
    for pos in range(1, len(text_indices)):
        prev_idx = text_indices[pos - 1]
        curr_idx = text_indices[pos]
        prev_c = chunks[prev_idx]
        curr_c = chunks[curr_idx]
        if prev_c.get("chapter", "") != curr_c.get("chapter", ""):
            continue
        prev_page = int(prev_c.get("page_end") or prev_c.get("page_start") or 0)
        curr_page = int(curr_c.get("page_start") or 0)
        if not (0 <= curr_page - prev_page <= 1):
            continue

        c_orig = orig_texts[curr_idx].lstrip()
        p_orig = orig_texts[prev_idx].rstrip()
        if not c_orig or not c_orig[0].islower():
            continue

        # 1. Prepend trailing unfinished fragment from prev (using text BEFORE prev had completion appended)
        frag = _trailing_incomplete_fragment(healed_before_append[prev_idx])
        if frag and not c_orig.startswith(frag):
            joined = f"{frag} {c_orig}".strip()
            new_texts[curr_idx] = joined
            healed_before_append[curr_idx] = joined

        # 2. Append opening sentence completion from curr onto prev if prev ended mid-sentence
        if p_orig and p_orig[-1] not in ".?!:;)\"”":
            comp = _first_sentence_completion(c_orig)
            if comp and not p_orig.endswith(comp):
                new_texts[prev_idx] = f"{p_orig} {comp}".strip()

    out: List[Dict[str, Any]] = []
    for c, txt in zip(chunks, new_texts):
        nc = dict(c)
        nc["text"] = txt
        out.append(nc)
    return out


def upgrade_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    table_ids = {t["chunk_id"] for t in TABLE_CARDS}
    cleaned: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    replaced_tables: Dict[str, Dict[str, Any]] = {t["chunk_id"]: dict(t) for t in TABLE_CARDS}

    for chunk in chunks:
        cid = str(chunk.get("chunk_id") or "")
        if cid == "special-formulas":
            updated = dict(chunk)
            updated["section"] = "Tổng hợp công thức tính toán chuẩn hóa (Giáo trình Hoàng Minh Sơn, 2006)"
            updated["text"] = FORMULA_BANK_TEXT
            updated["doc2query"] = [
                "Công thức tính thời gian bit TB, chu kỳ bit, tốc độ truyền v",
                "Công thức tính thời gian lan truyền tín hiệu TS và hệ số k với Polyethylen",
                "Công thức điều kiện ràng buộc CSMA/CD và CSMA/CA",
                "Công thức định lý Nyquist và định lý Shannon tính S/N",
                "Công thức khoảng cách Hamming HD, MTBF, hiệu suất truyền E, chu kỳ AS-i, BEB",
            ]
            cleaned.append(updated)
            seen_ids.add(cid)
            continue

        if cid in table_ids:
            cleaned.append(replaced_tables[cid])
            seen_ids.add(cid)
            continue

        c = dict(chunk)
        if cid in FIGURE_CORRECTIONS:
            corr = FIGURE_CORRECTIONS[cid]
            c["text"] = corr["text"]
            if corr.get("labels"):
                c["labels"] = list(corr["labels"])
        else:
            c["text"] = clean_text_ocr(str(c.get("text", "")))
        if c.get("section"):
            c["section"] = clean_text_ocr(str(c["section"]))
        if isinstance(c.get("doc2query"), list):
            c["doc2query"] = [clean_text_ocr(str(q)) for q in c["doc2query"]]
        cleaned.append(c)
        if cid:
            seen_ids.add(cid)

    if "special-formulas" not in seen_ids:
        cleaned.append(
            {
                "chunk_id": "special-formulas",
                "type": "formula_table",
                "chapter": "Tổng hợp",
                "section": "Tổng hợp công thức tính toán chuẩn hóa (Giáo trình Hoàng Minh Sơn, 2006)",
                "page_start": 0,
                "page_end": 0,
                "text": FORMULA_BANK_TEXT,
                "doc2query": [],
            }
        )

    for tcard in TABLE_CARDS:
        if tcard["chunk_id"] not in seen_ids:
            cleaned.append(dict(tcard))
            seen_ids.add(tcard["chunk_id"])

    return heal_mid_sentence_boundaries(cleaned)


def upgrade_glossary(glossary: Dict[str, Any]) -> Dict[str, Any]:
    terms = list(glossary.get("terms") or [])
    seen_low = {t.strip().lower() for t in terms if t}
    for t in EXTRA_GLOSSARY_TERMS:
        if t.lower() not in seen_low:
            terms.append(t)
            seen_low.add(t.lower())

    syns: Dict[str, List[str]] = {}
    raw_syns = glossary.get("synonyms") or {}
    if isinstance(raw_syns, dict):
        for k, v in raw_syns.items():
            syns[str(k)] = list(v) if isinstance(v, list) else [str(v)]
    for k, vals in EXTRA_SYNONYMS.items():
        existing = syns.get(k, [])
        ex_low = {x.lower() for x in existing}
        for v in vals:
            if v.lower() not in ex_low:
                existing.append(v)
                ex_low.add(v.lower())
        syns[k] = existing

    return {"terms": terms, "synonyms": syns}


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean textbook OCR chunks, upgrade formulas, and add structured table cards")
    parser.add_argument("--chunks", default="index/chunks.jsonl")
    parser.add_argument("--glossary", default="index/glossary.json")
    args = parser.parse_args()

    chunks_path = Path(args.chunks)
    raw_chunks = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    upgraded = upgrade_chunks(raw_chunks)
    with chunks_path.open("w", encoding="utf-8") as f:
        for c in upgraded:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    glossary_path = Path(args.glossary)
    cur_glossary = json.loads(glossary_path.read_text(encoding="utf-8")) if glossary_path.exists() else {}
    new_glossary = upgrade_glossary(cur_glossary)
    glossary_path.write_text(json.dumps(new_glossary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Upgraded {len(upgraded)} chunks in {chunks_path} "
        f"(+{sum(1 for c in upgraded if c.get('type') == 'table')} table cards) "
        f"and {len(new_glossary['terms'])} glossary terms."
    )


if __name__ == "__main__":
    main()
