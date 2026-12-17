"""
Unit Test Suite (12 trường hợp thực tế) cho Bộ Nhận diện, Tách & Sắp xếp Đáp án Tổng quát
(Universal Option Detector & Sorter — `src/multimodal_input.py`, +0.000B tham số, 100% Offline):
  (1)  Markdown **A.**, (A), [A], a)
  (2)  Nhãn kép do nút tròn D. A., O. B., 0. C., • D.
  (3)  Badge trần A, B, C, D không dấu chấm (text & 2D boxes)
  (4)  Đúng/Sai không nhãn & đánh số 1./2./3./4.
  (5)  Nhãn giả giữa câu (`tại trạm A. Sau đó gửi tới cổng B:`)
  (6)  Mất nhãn B. ở giữa A. và C. (không dồn B vào A, không dịch C lên B)
  (7)  1 cột 1 dòng
  (8)  1 cột nhiều dòng (3 dòng / phương án)
  (9)  Lưới 2×2 kiểu chữ Z (phương án 2 dòng công thức)
  (10) Lưới 2×2 kiểu chữ N (cột trái A–B, cột phải C–D -> xuất chuẩn A, B, C, D)
  (11) Inline 1 hàng (`A. 10 Ω   B. 20 Ω   C. 50 Ω   D. 100 Ω`)
  (12) Đề nhiều câu nối tiếp (Câu 1 + Câu 2) không nuốt chữ lẫn nhau
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["OFFLINE_MODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.multimodal_input import (
    parse_options_from_2d_boxes,
    parse_questions_from_text,
)


def test_case_01_markdown_and_variant_labels() -> None:
    text = (
        "Câu 1. Chuẩn vật lý nào hỗ trợ truyền dẫn vi sai đa điểm?\n"
        "**A.** RS-232 điểm-điểm\n"
        "(B) RS-485 vi sai đối xứng\n"
        "[C] Vòng dòng 20 mA\n"
        "d) Cáp quang đơn mode\n"
    )
    items = parse_questions_from_text(text)
    assert len(items) == 1, f"Case 1 failed: {items}"
    opts = items[0]["options"]
    assert list(opts.keys()) == ["A", "B", "C", "D"]
    assert opts["A"] == "RS-232 điểm-điểm", opts
    assert opts["B"] == "RS-485 vi sai đối xứng", opts
    assert opts["C"] == "Vòng dòng 20 mA", opts
    assert opts["D"] == "Cáp quang đơn mode", opts
    print("  [PASS] (1)  Markdown **A.**, (A), [A], a)/d)")


def test_case_02_double_labels_from_radio() -> None:
    text = (
        "Câu 10. (Chọn nhiều đáp án) Trong kiến trúc TCP/IP, những giao thức nào thuộc lớp ứng dụng?\n"
        "D. A. FTP và TELNET\n"
        "O. B. SMTP\n"
        "0. C. SNMP và DNS\n"
        "• D. ARP, RARP và ICMP\n"
    )
    items = parse_questions_from_text(text)
    assert len(items) == 1, f"Case 2 failed: {items}"
    it = items[0]
    assert it["detected_mode"] == "multi_choice", it
    assert list(it["options"].keys()) == ["A", "B", "C", "D"]
    assert it["options"]["A"] == "FTP và TELNET", it["options"]
    assert it["options"]["B"] == "SMTP", it["options"]
    assert it["options"]["C"] == "SNMP và DNS", it["options"]
    assert it["options"]["D"] == "ARP, RARP và ICMP", it["options"]
    dbg = it.get("option_parse_debug") or {}
    assert dbg.get("stripped_radio_count", 0) >= 4, dbg
    print(f"  [PASS] (2)  Nhãn kép do nút tròn D. A., O. B., 0. C., • D. (stripped={dbg['stripped_radio_count']})")


def test_case_03_bare_badges_no_dot() -> None:
    # 3a. Bare badges on same line without dot
    text = (
        "Thứ tự các cấp mạng công nghiệp đi từ dưới lên trên là gì?\n"
        "A Bus trường -> Bus hệ thống -> Mạng xí nghiệp -> Mạng công ty\n"
        "B Mạng công ty -> Mạng xí nghiệp -> Bus hệ thống -> Bus trường\n"
        "C Bus hệ thống -> Bus trường -> Mạng công ty -> Mạng xí nghiệp\n"
        "D Mạng xí nghiệp -> Bus trường -> Mạng công ty -> Bus hệ thống\n"
    )
    items = parse_questions_from_text(text)
    assert len(items) == 1 and list(items[0]["options"].keys()) == ["A", "B", "C", "D"], items
    assert items[0]["options"]["A"].startswith("Bus trường"), items[0]["options"]

    # 3b. Bare badges on standalone lines (HTML card copy)
    text_card = (
        "CHỌN 1 ĐÁP ÁN\n"
        "Chuẩn mạng nào dùng khung tổng Summation Frame?\n"
        "A\nINTERBUS\n"
        "B\nCAN\n"
        "C\nPROFIBUS-PA\n"
        "D\nModbus RTU\n"
    )
    items2 = parse_questions_from_text(text_card)
    assert len(items2) == 1 and items2[0]["options"] == {
        "A": "INTERBUS",
        "B": "CAN",
        "C": "PROFIBUS-PA",
        "D": "Modbus RTU",
    }, items2
    print("  [PASS] (3)  Badge trần A, B, C, D không dấu chấm (same-line & standalone card)")


def test_case_04_unlabeled_tf_and_numbered_1234() -> None:
    # 4a. Unlabeled True/False even with declarative sentence (no '?')
    text_tf = (
        "Chuẩn RS-485 sử dụng tín hiệu điện áp chênh lệch đối xứng giữa hai dây dẫn.\n"
        "Đúng\n"
        "Sai\n"
    )
    items_tf = parse_questions_from_text(text_tf)
    assert len(items_tf) == 1, items_tf
    assert items_tf[0]["detected_mode"] == "true_false", items_tf[0]
    assert items_tf[0]["options"] == {"A": "Đúng", "B": "Sai"}, items_tf[0]

    # 4b. Numbered 1. 2. 3. 4.
    text_num = (
        "Điện trở kết thúc tiêu chuẩn ở mỗi đầu đường dây RS-485 là bao nhiêu?\n"
        "1. 50 Ω\n"
        "2. 75 Ω\n"
        "3. 120 Ω\n"
        "4. 240 Ω\n"
    )
    items_num = parse_questions_from_text(text_num)
    assert len(items_num) == 1 and items_num[0]["options"] == {
        "A": "50 Ω",
        "B": "75 Ω",
        "C": "120 Ω",
        "D": "240 Ω",
    }, items_num
    print("  [PASS] (4)  Đúng/Sai không nhãn & đánh số 1./2./3./4.")


def test_case_05_false_mid_sentence_labels() -> None:
    text = (
        "Câu 5. Tín hiệu truyền tại trạm A. Sau đó gửi tới cổng B: kiểm tra trên lớp C. thuộc nhóm D. cho kết quả nào?\n"
        "A. Mất đồng bộ khung dữ liệu\n"
        "B. Suy hao tín hiệu vượt ngưỡng\n"
        "C. Truyền nhận bình thường không lỗi\n"
        "D. Xung đột truy nhập bus\n"
    )
    items = parse_questions_from_text(text)
    assert len(items) == 1, f"Case 5 failed: {items}"
    q = items[0]["question"]
    assert "tại trạm A." in q and "tới cổng B:" in q and "lớp C." in q and "nhóm D." in q, f"Question bị cắt nhầm: {q}"
    assert items[0]["options"] == {
        "A": "Mất đồng bộ khung dữ liệu",
        "B": "Suy hao tín hiệu vượt ngưỡng",
        "C": "Truyền nhận bình thường không lỗi",
        "D": "Xung đột truy nhập bus",
    }, items[0]["options"]
    print("  [PASS] (5)  Nhãn giả giữa câu (trạm A., cổng B:, lớp C., nhóm D.) không bị cắt nhầm")


def test_case_06_missing_label_B_recovery() -> None:
    # 6a. Missing B on adjacent line
    text_1 = (
        "Câu 6. Điện trở kết thúc tiêu chuẩn RS-485 ở mỗi đầu cáp là bao nhiêu?\n"
        "A. 50 Ω\n"
        "120 Ω\n"
        "C. 75 Ω\n"
        "D. 240 Ω\n"
    )
    items_1 = parse_questions_from_text(text_1)
    assert len(items_1) == 1, items_1
    assert items_1[0]["options"] == {"A": "50 Ω", "B": "120 Ω", "C": "75 Ω", "D": "240 Ω"}, items_1[0]
    assert items_1[0]["option_parse_debug"]["recovered_missing_labels"] == ["B"], items_1[0]["option_parse_debug"]

    # 6b. Missing B with blank line separation and multi-line A
    text_2 = (
        "Câu 6. Phát biểu nào đúng về giao thức CAN?\n"
        "A. Sử dụng cơ chế CSMA/CA phân xử không phá hủy\n"
        "theo mức ưu tiên của mã định danh khung.\n"
        "\n"
        "Sử dụng vòng thẻ bài Token Passing tuần tự giữa các nút.\n"
        "C. Chỉ hỗ trợ tối đa 2 trạm điểm-điểm.\n"
        "D. Không có cơ chế phát hiện lỗi CRC.\n"
    )
    items_2 = parse_questions_from_text(text_2)
    assert len(items_2) == 1, items_2
    opts_2 = items_2[0]["options"]
    assert "CSMA/CA" in opts_2["A"] and "Token Passing" not in opts_2["A"], opts_2
    assert "Token Passing" in opts_2["B"], opts_2
    assert "tối đa 2 trạm" in opts_2["C"], opts_2
    assert "CRC" in opts_2["D"], opts_2
    assert items_2[0]["option_parse_debug"]["recovered_missing_labels"] == ["B"]
    print("  [PASS] (6)  Phục hồi nhãn khuyết B. giữa A. và C. (không dồn B vào A, không dịch C)")


def test_case_07_single_col_single_line() -> None:
    text = (
        "Câu 7. Chiều dài tối đa một đoạn mạng RS-485 không dùng bộ lặp là bao nhiêu?\n"
        "A. 15 m\n"
        "B. 100 m\n"
        "C. 500 m\n"
        "D. 1200 m\n"
    )
    items = parse_questions_from_text(text)
    assert len(items) == 1 and items[0]["option_parse_debug"]["layout_type"] == "single_col"
    assert items[0]["options"] == {"A": "15 m", "B": "100 m", "C": "500 m", "D": "1200 m"}
    print("  [PASS] (7)  1 cột 1 dòng (single_col)")


def test_case_08_single_col_multiline_3lines() -> None:
    text = (
        "Câu 8. So sánh INTERBUS và CAN, phát biểu nào chính xác nhất?\n"
        "A. INTERBUS dùng cấu trúc mạch vòng tích cực\n"
        "truyền khung tổng Summation Frame qua thanh ghi dịch\n"
        "cho tốc độ quét xác định chu kỳ.\n"
        "B. INTERBUS dùng CSMA/CD giống Ethernet văn phòng\n"
        "nên xảy ra xung đột khi tải mạng cao\n"
        "và không đảm bảo tính thời gian thực.\n"
        "C. CAN dùng Master/Slave hỏi tuần tự\n"
        "không cho phép các trạm tự phát dữ liệu\n"
        "khi có sự kiện khẩn cấp trên bus.\n"
        "D. Cả hai đều chỉ chạy trên cáp đồng trục\n"
        "với chiều dài giới hạn dưới 50 mét\n"
        "và không hỗ trợ phát hiện lỗi CRC.\n"
    )
    items = parse_questions_from_text(text)
    assert len(items) == 1, items
    opts = items[0]["options"]
    assert "mạch vòng tích cực" in opts["A"] and "xác định chu kỳ" in opts["A"], opts["A"]
    assert "CSMA/CD" in opts["B"] and "thời gian thực" in opts["B"], opts["B"]
    assert "Master/Slave" in opts["C"] and "khẩn cấp trên bus" in opts["C"], opts["C"]
    assert "cáp đồng trục" in opts["D"] and "lỗi CRC" in opts["D"], opts["D"]
    print("  [PASS] (8)  1 cột nhiều dòng (3 dòng/phương án giữ trọn nội dung)")


def test_case_09_grid_2x2_Z_order_multiline_formula() -> None:
    # 2D boxes: Z-order (Left: A, C | Right: B, D), mỗi thẻ có 2 dòng công thức
    boxes = [
        (40.0, 20.0, 920.0, 50.0, "Cho kênh có băng thông H = 250 kHz, hãy xác định C_max và V_max?"),
        # Card A (Left-Top, 2 lines)
        (40.0, 100.0, 68.0, 128.0, "A"),
        (80.0, 100.0, 380.0, 128.0, "C_max = 1,5 Mbit/s"),
        (80.0, 134.0, 370.0, 162.0, "V_max = 0,5 Mbit/s"),
        # Card B (Right-Top, 2 lines)
        (540.0, 100.0, 568.0, 128.0, "B"),
        (580.0, 100.0, 880.0, 128.0, "C_max = 2,0 Mbit/s"),
        (580.0, 134.0, 870.0, 162.0, "V_max = 1,0 Mbit/s"),
        # Card C (Left-Bottom, 2 lines)
        (40.0, 230.0, 68.0, 258.0, "C"),
        (80.0, 230.0, 380.0, 258.0, "C_max = 0,5 Mbit/s"),
        (80.0, 264.0, 370.0, 292.0, "V_max = 1,5 Mbit/s"),
        # Card D (Right-Bottom, 2 lines)
        (540.0, 230.0, 568.0, 258.0, "D"),
        (580.0, 230.0, 880.0, 258.0, "C_max = 1,0 Mbit/s"),
        (580.0, 264.0, 870.0, 292.0, "V_max = 0,25 Mbit/s"),
    ]
    res = parse_options_from_2d_boxes(boxes, image_width=1000.0)
    assert res is not None, "Case 9 returned None"
    assert res["option_parse_debug"]["layout_type"] == "grid_2x2_Z", res["option_parse_debug"]
    assert list(res["options"].keys()) == ["A", "B", "C", "D"]
    assert res["options"]["A"] == "C_max = 1,5 Mbit/s V_max = 0,5 Mbit/s", res["options"]
    assert res["options"]["B"] == "C_max = 2,0 Mbit/s V_max = 1,0 Mbit/s", res["options"]
    assert res["options"]["C"] == "C_max = 0,5 Mbit/s V_max = 1,5 Mbit/s", res["options"]
    assert res["options"]["D"] == "C_max = 1,0 Mbit/s V_max = 0,25 Mbit/s", res["options"]
    print("  [PASS] (9)  Lưới 2×2 kiểu chữ Z (2 dòng công thức mỗi thẻ, không trộn cột)")


def test_case_10_grid_2x2_N_order_sorted_ABCD() -> None:
    # 10a. 2D boxes: N-order (Left: A, B | Right: C, D) -> MUST sort to A, B, C, D!
    boxes_n = [
        (40.0, 20.0, 920.0, 50.0, "Số tải đơn vị tối đa của chuẩn RS-485 không dùng bộ lặp là bao nhiêu?"),
        # Left column: A (top), B (bottom)
        (40.0, 100.0, 68.0, 128.0, "A"),
        (80.0, 100.0, 350.0, 128.0, "Tối đa 32 tải đơn vị"),
        (40.0, 210.0, 68.0, 238.0, "B"),
        (80.0, 210.0, 350.0, 238.0, "Tối đa 16 tải đơn vị"),
        # Right column: C (top), D (bottom)
        (540.0, 100.0, 568.0, 128.0, "C"),
        (580.0, 100.0, 860.0, 128.0, "Tối đa 64 tải đơn vị"),
        (540.0, 210.0, 568.0, 238.0, "D"),
        (580.0, 210.0, 860.0, 238.0, "Tối đa 128 tải đơn vị"),
    ]
    res_n = parse_options_from_2d_boxes(boxes_n, image_width=1000.0)
    assert res_n is not None, "Case 10a returned None"
    assert res_n["option_parse_debug"]["layout_type"] == "grid_2x2_N", res_n["option_parse_debug"]
    assert list(res_n["options"].keys()) == ["A", "B", "C", "D"]
    assert res_n["options"] == {
        "A": "Tối đa 32 tải đơn vị",
        "B": "Tối đa 16 tải đơn vị",
        "C": "Tối đa 64 tải đơn vị",
        "D": "Tối đa 128 tải đơn vị",
    }, res_n["options"]

    # 10b. Text copied from 2-col N-order PDF (`A. ...   C. ...\nB. ...   D. ...`)
    text_n = (
        "Câu 10. Chuẩn RS-485 hỗ trợ tối đa bao nhiêu tải đơn vị?\n"
        "A. 32 UL     C. 64 UL\n"
        "B. 16 UL     D. 128 UL\n"
    )
    items_n = parse_questions_from_text(text_n)
    assert len(items_n) == 1, items_n
    assert items_n[0]["option_parse_debug"]["layout_type"] == "grid_2x2_N", items_n[0]
    assert list(items_n[0]["options"].keys()) == ["A", "B", "C", "D"]
    assert items_n[0]["options"] == {"A": "32 UL", "B": "16 UL", "C": "64 UL", "D": "128 UL"}, items_n[0]
    print("  [PASS] (10) Lưới 2×2 kiểu chữ N (2D boxes & 2-col text -> chuẩn A, B, C, D)")


def test_case_11_inline_single_row() -> None:
    text = (
        "Câu 11. Tổng trở kháng tương đương của 10 điện trở 100 Ω mắc song song là bao nhiêu?\n"
        "A. 10 Ω   B. 20 Ω   C. 50 Ω   D. 100 Ω\n"
    )
    items = parse_questions_from_text(text)
    assert len(items) == 1, items
    assert items[0]["option_parse_debug"]["layout_type"] == "inline", items[0]["option_parse_debug"]
    assert items[0]["options"] == {"A": "10 Ω", "B": "20 Ω", "C": "50 Ω", "D": "100 Ω"}, items[0]

    text_tf = "Câu 11b. (Đúng/sai) RS-485 dùng tín hiệu vi sai.\nA. Đúng   B. Sai\n"
    items_tf = parse_questions_from_text(text_tf)
    assert len(items_tf) == 1 and items_tf[0]["detected_mode"] == "true_false"
    assert items_tf[0]["options"] == {"A": "Đúng", "B": "Sai"}
    print("  [PASS] (11) Inline 1 hàng (A. 10 Ω   B. 20 Ω   C. 50 Ω   D. 100 Ω & Đúng/Sai)")


def test_case_12_consecutive_multi_question_no_bleed() -> None:
    text = (
        "Câu 1. Chuẩn RS-485 sử dụng điện trở đầu cuối bao nhiêu?\n"
        "A. 50 Ω\n"
        "B. 75 Ω\n"
        "C. 120 Ω\n"
        "D. 240 Ω\n"
        "Câu 2. (Chọn nhiều đáp án) Những giao thức nào thuộc lớp ứng dụng TCP/IP?\n"
        "A. FTP và TELNET\n"
        "B. SMTP\n"
        "C. SNMP và DNS\n"
        "D. ARP, RARP và ICMP\n"
    )
    items = parse_questions_from_text(text)
    assert len(items) == 2, f"Expected 2 questions, got {len(items)}: {items}"
    assert items[0]["id"] == "Câu 1" and items[0]["options"]["D"] == "240 Ω", items[0]
    assert "Câu 2" not in items[0]["options"]["D"], items[0]
    assert items[1]["id"] == "Câu 2" and items[1]["detected_mode"] == "multi_choice", items[1]
    assert items[1]["options"]["A"] == "FTP và TELNET" and items[1]["options"]["D"] == "ARP, RARP và ICMP", items[1]
    print("  [PASS] (12) Đề nhiều câu nối tiếp (Câu 1 + Câu 2 không nuốt chữ lẫn nhau)")


def test_case_13_implicit_true_false_and_guardrails() -> None:
    # Dương tính 1: Xét nhận định đơn lẻ trong ngoặc kép + "Lựa chọn nào đúng?" (KHÔNG có dòng A/B)
    tf1 = (
        'Xét nhận định sau: "Mạng Ethernet công nghiệp dùng CSMA/CD đảm bảo tính tất định '
        'thời gian thực tuyệt đối như TDMA." Lựa chọn nào đúng?'
    )
    items1 = parse_questions_from_text(tf1)
    assert len(items1) == 1, items1
    assert items1[0]["detected_mode"] == "true_false", items1[0]
    assert items1[0]["options"] == {"A": "Đúng", "B": "Sai"}, items1[0]
    assert items1[0].get("auto_synthesized_tf") is True, items1[0]

    # Dương tính 2: Câu hỏi trực tiếp "đúng hay sai" không có A/B
    tf2 = "Đúng hay sai: Chuẩn RS-485 hỗ trợ truyền tín hiệu vi sai cân bằng trên cặp dây xoắn?"
    items2 = parse_questions_from_text(tf2)
    assert len(items2) == 1 and items2[0]["detected_mode"] == "true_false" and items2[0].get("auto_synthesized_tf") is True

    # Dương tính 3: Tiếng Anh True or False không có A/B
    tf3 = "True or False: Modbus RTU uses CRC-16 for frame error detection."
    items3 = parse_questions_from_text(tf3)
    assert len(items3) == 1 and items3[0]["detected_mode"] == "true_false" and items3[0].get("auto_synthesized_tf") is True

    # Âm tính 1 (Anti-False-Positive): Câu tính toán thiếu phương án -> CẤM nhận nhầm Đúng/Sai!
    neg1 = "Một kênh truyền có băng thông B = 20 kHz, SNR = 20 dB. Tốc độ truyền tối đa là bao nhiêu?"
    assert parse_questions_from_text(neg1) == [], parse_questions_from_text(neg1)

    # Âm tính 2: Câu chọn nhiều đáp án thiếu phương án -> CẤM nhận nhầm Đúng/Sai!
    neg2 = "Những giao thức nào sau đây thuộc lớp ứng dụng? (Chọn 2 đáp án)"
    assert parse_questions_from_text(neg2) == [], parse_questions_from_text(neg2)

    # Âm tính 3: Văn bản còn sót nhãn B., C. -> CẤM nhận nhầm Đúng/Sai!
    neg3 = "Nhận định sau có đúng không?\nB. RS-485 dùng tín hiệu vi sai\nC. RS-232 truyền điểm-điểm"
    assert parse_questions_from_text(neg3) == [], parse_questions_from_text(neg3)

    # Âm tính 4: Câu hỏi MCQ mở thông thường thiếu đáp án -> CẤM nhận nhầm Đúng/Sai!
    neg4 = "Trong mô hình phân cấp nhà máy, thứ tự các cấp mạng là gì?"
    assert parse_questions_from_text(neg4) == [], parse_questions_from_text(neg4)
    print("  [PASS] (13) Implicit True/False Auto-Detection (3 dương tính + 4 hàng rào âm tính)")


def test_case_14_glued_options_and_false_positive_guards() -> None:
    # 14a. Dính sát không khoảng trắng: ?A. / .B. / .C. / UTP.D.
    g1 = (
        "Chuẩn mạng nào sau đây sử dụng cáp xoắn đôi có chống nhiễu?A. RS-232 truyền 15m."
        "B. Mạng token ring 4 byte.C. Ethernet văn phòng dùng cáp UTP."
        "D. PROFIBUS-DP dùng cáp STP."
    )
    it1 = parse_questions_from_text(g1)
    assert len(it1) == 1, it1
    assert list(it1[0]["options"].keys()) == ["A", "B", "C", "D"], it1[0]
    assert "RS-232" in it1[0]["options"]["A"]
    assert "4 byte" in it1[0]["options"]["B"]
    assert "UTP" in it1[0]["options"]["C"]
    assert "PROFIBUS-DP" in it1[0]["options"]["D"]

    # 14b. Dính sau `)`, `:`, `$`, `**A.**`, `(A)`, `[A]`, `a)`
    g2 = "Tính tốc độ tối đa (kbit/s):A. $10$.B. $20$.C. $30$.D. $40$"
    it2 = parse_questions_from_text(g2)
    assert len(it2) == 1 and it2[0]["options"] == {"A": "10.", "B": "20.", "C": "30.", "D": "40"}, it2

    g3 = "Giá trị $x$ bằng bao nhiêu?$A. 10 byte.B. 20 byte.C. 30 byte.D. 40 byte"
    it3 = parse_questions_from_text(g3)
    assert len(it3) == 1 and list(it3[0]["options"].keys()) == ["A", "B", "C", "D"], it3
    assert "10 byte" in it3[0]["options"]["A"] and "40 byte" in it3[0]["options"]["D"], it3

    g4 = "Chọn chuẩn đúng?**A.** Một**B.** Hai**C.** Ba**D.** Bốn"
    it4 = parse_questions_from_text(g4)
    assert len(it4) == 1 and it4[0]["options"] == {"A": "Một", "B": "Hai", "C": "Ba", "D": "Bốn"}, it4

    g5 = "Chọn giao thức phù hợp?(A) CAN(B) HART(C) Modbus(D) INTERBUS"
    it5 = parse_questions_from_text(g5)
    assert len(it5) == 1 and it5[0]["options"] == {"A": "CAN", "B": "HART", "C": "Modbus", "D": "INTERBUS"}, it5

    g6 = "Phát biểu nào đúng)a) Mục một.b) Mục hai.c) Mục ba.d) Mục bốn"
    it6 = parse_questions_from_text(g6)
    assert len(it6) == 1 and list(it6[0]["options"].keys()) == ["A", "B", "C", "D"], it6

    # 14c. False-Positive Guards: U.S.A., e.g., i.e., v.v., 802.1Q, DP-V1, trạm A., cổng B:, hình C., bảng D., lớp A.
    g_fp = (
        "Tổ chức tiêu chuẩn U.S.A. (e.g. IEEE 802.1Q, i.e. PROFIBUS DP-V1, v.v.) "
        "quy định tín hiệu tại trạm A. đi qua cổng B: như hình C. và bảng D. của lớp A. là gì?"
        "A. Chuẩn công nghiệp.B. Chuẩn văn phòng.C. Chuẩn dân dụng.D. Chuẩn viễn thông."
    )
    it_fp = parse_questions_from_text(g_fp)
    assert len(it_fp) == 1, it_fp
    q_fp = it_fp[0]["question"]
    for keep in ("U.S.A.", "e.g.", "802.1Q", "i.e.", "DP-V1", "v.v.", "trạm A.", "cổng B:", "hình C.", "bảng D.", "lớp A."):
        assert keep in q_fp, f"Question bị cắt nhầm token '{keep}': {q_fp}"
    assert list(it_fp[0]["options"].keys()) == ["A", "B", "C", "D"], it_fp[0]

    # 14d. Nhiều câu nối tiếp đánh số đầu dòng `1. ... \n A. ... \n 2. ... \n A. ...`
    multi_num = (
        "1. Điện trở kết thúc chuẩn RS-485 là bao nhiêu?\n"
        "A. 50 Ω\nB. 75 Ω\nC. 120 Ω\nD. 240 Ω\n"
        "2. Giao thức nào dùng khung tổng Summation Frame?\n"
        "A. CAN\nB. INTERBUS\nC. Modbus\nD. HART\n"
    )
    it_mn = parse_questions_from_text(multi_num)
    assert len(it_mn) == 2, it_mn
    assert it_mn[0]["options"]["C"] == "120 Ω" and it_mn[1]["options"]["B"] == "INTERBUS", it_mn
    print("  [PASS] (14) Glued options (?A. .B. UTP.D. $A. **A.** (A) a)) + False-Positive Guards + Multi-Q numbered")


def run_all() -> None:
    print("=== KIỂM CHỨNG UNIVERSAL OPTION DETECTOR & SORTER (14 TRƯỜNG HỢP) ===")
    test_case_01_markdown_and_variant_labels()
    test_case_02_double_labels_from_radio()
    test_case_03_bare_badges_no_dot()
    test_case_04_unlabeled_tf_and_numbered_1234()
    test_case_05_false_mid_sentence_labels()
    test_case_06_missing_label_B_recovery()
    test_case_07_single_col_single_line()
    test_case_08_single_col_multiline_3lines()
    test_case_09_grid_2x2_Z_order_multiline_formula()
    test_case_10_grid_2x2_N_order_sorted_ABCD()
    test_case_11_inline_single_row()
    test_case_12_consecutive_multi_question_no_bleed()
    test_case_13_implicit_true_false_and_guardrails()
    test_case_14_glued_options_and_false_positive_guards()
    print("=== ALL 14/14 UNIVERSAL OPTION PARSER + GLUED + IMPLICIT T/F CASES PASSED 100%! ===")


if __name__ == "__main__":
    run_all()
