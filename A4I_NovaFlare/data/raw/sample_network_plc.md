# Hướng dẫn Chẩn đoán Lỗi Mạng Modbus TCP và Cấu hình VLAN/IP cho PLC

## 1. Quy hoạch VLAN và Địa chỉ IP Công nghiệp

Mạng tự động hóa nhà máy cần tách biệt khỏi mạng văn phòng qua Switch công nghiệp Layer 3 hỗ trợ gắn nhãn `IEEE 802.1Q` nhằm cô lập Broadcast Storm và ổn định độ trễ cho giao thức **Modbus TCP**.

| Mã VLAN | Tên phân vùng | Dải mạng (Subnet) | Subnet Mask | Default Gateway | Quy tắc truy cập và Chức năng |
| :--- | :--- | :--- | :--- | :--- | :--- |
| VLAN 10 | PLC_Control | 192.168.10.0/24 | 255.255.255.0 | 192.168.10.1 | Dải IP tĩnh `.10`–`.99` cho PLC, chu kỳ quét 100 ms |
| VLAN 20 | SCADA_HMI | 192.168.20.0/24 | 255.255.255.0 | 192.168.20.1 | Máy chủ SCADA/HMI, ACL chỉ mở kết nối sang VLAN 10 qua cổng TCP 502 |
| VLAN 30 | Engineering | 192.168.30.0/24 | 255.255.255.0 | 192.168.30.1 | Máy trạm kỹ thuật nạp chương trình và chẩn đoán |

**Định tuyến liên VLAN (Inter-VLAN Routing):**
Khi SCADA thuộc `VLAN 20` (`192.168.20.x`) đọc dữ liệu từ PLC thuộc `VLAN 10` (`192.168.10.x`), trên PLC bắt buộc phải khai báo **Default Gateway** là `192.168.10.1`. Nếu bỏ trống hoặc đặt sai Default Gateway, thiết bị cùng `VLAN 10` vẫn `ping` thấy PLC bình thường, nhưng kết nối Modbus TCP từ `VLAN 20` tới cổng **TCP 502** sẽ báo `Connection Timed Out`. Cổng Trunk giữa các Switch cần đồng bộ **Native VLAN** (`VLAN 99`).

## 2. Chẩn đoán Mã Ngoại lệ (Exception Codes) trên Modbus TCP

Khi phiên TCP trên cổng `502` đã thiết lập nhưng tầng ứng dụng gặp lỗi, PLC hoặc Gateway sẽ trả về mã ngoại lệ:

| Mã lỗi | Tên ngoại lệ | Nguyên nhân kỹ thuật phổ biến | Biện pháp khắc phục |
| :--- | :--- | :--- | :--- |
| 0x01 | Illegal Function | Gọi Function Code không được PLC hỗ trợ | Kiểm tra mã hàm như 0x03 (đọc Holding Register) hoặc 0x06 |
| 0x02 | Illegal Data Address | Truy cập vùng nhớ chưa khai báo hoặc lệch địa chỉ 1-based và 0-based | Đối chiếu bảng thanh ghi; thanh ghi 40001 ứng với offset 0x0000 |
| 0x06 | Slave Device Busy | CPU của PLC quá tải vòng quét hoặc đang ghi EEPROM | Tăng chu kỳ quét lên tối thiểu 200 ms và thử lại |
| 0x0B | Gateway Target Device Failed to Respond | Thiết bị RS-485 sau bộ chuyển đổi Modbus TCP-sang-RTU mất kết nối hoặc sai Unit ID | Kiểm tra dây RS-485, Baud/Parity và khớp trường Unit ID (1 đến 247) với địa chỉ Slave |

## 3. Lỗi Cạn kiệt Socket và Trùng Địa chỉ IP

### 3.1. Treo kết nối ngầm (Half-Open Socket)
Các dòng PLC cỡ nhỏ thường giới hạn tối đa **8 kết nối TCP đồng thời**. Nếu máy trạm SCADA sập nguồn đột ngột mà không gửi cờ `TCP FIN`, các phiên treo (zombie sockets) vẫn chiếm chỗ khiến PLC từ chối kết nối mới bằng gói `TCP RST`. Cần bật **TCP Keep-Alive** trên PLC với thời gian chờ **30 giây** (thay vì mặc định 7200 giây), đặt `Response Timeout = 1000 ms` và tối đa `3` lần thử lại.

### 3.2. Xung đột IP (Duplicate IP)
Hai thiết bị trùng IP tĩnh trong `VLAN 10` gây mất gói theo chu kỳ 30–60 giây khi bảng ARP làm mới. Kiểm tra nhanh bằng lệnh `arp -a` hoặc bắt gói Gratuitous ARP trên Wireshark.
