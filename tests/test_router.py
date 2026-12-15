from src.router import route


def test_route_explicit_type():
    assert route("Câu hỏi bất kỳ", {"A": "1", "B": "2"}, given_type="calc") == "calc"
    assert route("Câu hỏi bất kỳ", None, given_type="TF") == "tf"


def test_route_multi():
    q = "Chọn tất cả các phát biểu đúng về PROFIBUS-DP:"
    assert route(q, {"A": "a", "B": "b"}) == "multi"
    assert route("Những đáp án nào sau đây đúng về CAN?", {"A": "a", "B": "b"}) == "multi"
    assert route("Những phương pháp truy nhập bus nào sau đây có tính xác định?", {"A": "a", "B": "b"}) == "multi"


def test_route_tf():
    assert route("Nhận định sau đúng hay sai: CAN dùng CSMA/CA.", None) == "tf"
    assert route("Đánh giá đúng/sai: Ethernet là mạng vòng.", {"A": "Đúng", "B": "Sai"}) == "tf"
    assert route("Chuẩn RS-485 hai dây cho phép truyền bán song công.", {"A": "Đúng", "B": "Sai"}) == "tf"


def test_route_calc():
    q = "Một mạng truyền với tốc độ 10 Mbit/s. Tính thời gian truyền một khung 1000 bit?"
    assert route(q, {"A": "100 µs", "B": "10 µs"}) == "calc"
    q2 = "Xác định độ dài cáp tối đa khi tốc độ baud là 500 kbps?"
    assert route(q2, {"A": "100 m", "B": "200 m"}) == "calc"


def test_route_single_default():
    q = "Chuẩn mạng nào sau đây sử dụng cấu trúc mạng hình sao và cáp xoắn cặp?"
    assert route(q, {"A": "10BASE-T", "B": "10BASE2", "C": "10BASE5", "D": "Token Ring"}) == "single"
