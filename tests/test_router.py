from src.router import route


def test_route_explicit_type():
    assert route("Câu hỏi bất kỳ", {"A": "1", "B": "2"}, given_type="calc") == "calc"
    assert route("Câu hỏi bất kỳ", None, given_type="TF") == "tf"


def test_route_multi():
    q = "Chọn tất cả các phát biểu đúng về PROFIBUS-DP:"
    assert route(q, {"A": "a", "B": "b"}) == "multi"
    assert route("Những đáp án nào sau đây đúng về CAN?", {"A": "a", "B": "b"}) == "multi"


def test_route_tf():
    assert route("Nhận định sau đúng hay sai: CAN dùng CSMA/CA.", None) == "tf"
    assert route("Đánh giá đúng/sai: Ethernet là mạng vòng.", {"A": "Đúng", "B": "Sai"}) == "tf"


def test_route_calc():
    q = "Một mạng truyền với tốc độ 10 Mbit/s. Tính thời gian truyền một khung 1000 bit?"
    assert route(q, {"A": "100 µs", "B": "10 µs"}) == "calc"
    q2 = "Xác định độ dài cáp tối đa khi tốc độ baud là 500 kbps?"
    assert route(q2, {"A": "100 m", "B": "200 m"}) == "calc"


def test_route_single_default():
    q = "Chuẩn mạng nào sau đây sử dụng cấu trúc mạng hình sao và cáp xoắn cặp?"
    assert route(q, {"A": "10BASE-T", "B": "10BASE2", "C": "10BASE5", "D": "Token Ring"}) == "single"


def test_route_spec_lookups_with_protocol_digits_stay_single():
    assert route(
        "Chuẩn RS-485 hỗ trợ tốc độ truyền tối đa bao nhiêu?",
        {"A": "10 Mbps", "B": "1 Mbps", "C": "115.2 kbps", "D": "100 Mbps"},
    ) == "single"
    assert route(
        "Chiều dài cáp tối đa của chuẩn 10BASE-T là bao nhiêu?",
        {"A": "100 m", "B": "185 m", "C": "500 m", "D": "2000 m"},
    ) == "single"
    assert route(
        "Chuẩn IEEE 802.3u tương ứng với tốc độ truyền nào?",
        {"A": "10 Mbps", "B": "100 Mbps", "C": "1 Gbps", "D": "10 Gbps"},
    ) == "single"
    assert route(
        "Trong dạng sóng FSK trên hình, đoạn bít 0 có tần số thế nào so với đoạn bít 1?",
        {"A": "Cao hơn", "B": "Thấp hơn", "C": "Bằng nhau", "D": "Không đổi"},
    ) == "single"
