# Bàn thử "tay trái chạm thùng bên cạnh ở ô 0 kệ B" (2026-12-25)
Không ROS, phát lại sai số định vị đã ghi của các lô có SLAM. Mọi khoảng cách tay–vật là khoảng cách THẬT của mô phỏng (`mj_geomDistance`); robot không biết chúng.
- `cyc.py SIMDIR OUT SO_TIEN_TRINH [TEN=GIA_TRI ...] -- idx...`: TRỌN lấy – chở – đặt (~65 s / 22 lượt, 11 tiến trình). `cy.py RUN[+RUN2] ...` in bảng ô sát cột, `inn.py` ô giữa, `margin.py TEN=RUN+RUN` khe nhỏ nhất của cả lượt, `depth.py` thân vào sâu bao nhiêu.
- `twist.py SIMDIR SO_TIEN_TRINH -- idx...`: độ vênh của hai bàn tay theo từng pha, so với góc xoay của thùng ở kệ B. `yawhist.py`: thùng bắt đầu xoay ở pha nào. `slope.py SIMDIR SO_TIEN_TRINH -- idx...`: thùng xoay bao nhiêu cho mỗi độ vênh ghi sai (mã cũ: −0,66; r = −0,93).
- `shot.py SIMDIR ANH.png IDX`: ảnh nhìn từ trên lúc tay trái gần vật bên cạnh nhất (`before_after_1110.png`). `full_slot0.py [CŨ MỚI]`: so các lô nhiệm vụ trọn vẹn, trên cùng kịch bản và riêng các kịch bản mới.
- `pr.sh NAME SIMDIR TUNE|UNSEEN [TEN=GIA_TRI ...]`: chỉ phần kệ B, thùng đặt sẵn NGAY NGẮN trong tay (~60 s / 44 lượt); `ps.py`, `yerr.py`, `ret.py` in bảng. Bàn này KHÔNG thấy được lỗi gốc, vì lỗi sinh ra ở kệ A.
- `TEN=GIA_TRI` ghi đè hằng số của `arms_mission.py`. `sets.sh`: các bộ kịch bản.

`runs/` (mỗi file `.json` = một lô; `*_trials/c_IDX.npy` 25 Hz: t, pha (0 raise … 6 retract), tay trái–thùng, tay trái–cột, tay phải–thùng, tay phải–cột [mm], góc thùng, góc thân, góc tưởng − góc thật [độ], thân x y, thùng x y z):
- Trọn chu trình, ô sát cột: `_U` 22 kịch bản chưa dùng, `_T` 22 đã dùng lúc chỉnh, `f*` 44 chưa từng dùng cho việc gì. `cO_*`, `fO` mã cũ · **`dR_*`, `fR` bản chọn (mã cũ + `note_seat`)** · `dA_*`, `mUT`, `fA` + tay khử lắc, nhịp gốc · `dN_*`, `fN` + tay khử lắc, nhịp bước ×1,25.
- Ô giữa, 22 kịch bản: `cO_I` cũ, `rI` bản chọn, `mI` khử lắc nhịp gốc, `V6_I` nhịp ×1,25. `rF`, `mF`: mã chính so với bản sao đã thử (giống hệt).
- `off_centre/`: thùng nhìn lệch 2–2,5 cm hoặc đặt lệch 2–3 cm ở kệ A (`tw2.py`), cũ và mới.
- Từ kệ B: `P0`/`U0` mã cũ (TUNE/UNSEEN) · `A1`/`UA`, `A6`, `B12` khử lắc, nhịp gốc · `V6`/`W6` nhịp ×1,25.

`experiment_firm_hold/`: tay khử hết lắc ngang lúc đi vào và lúc hạ, nhường theo lực khi ván đã đỡ. Khe rộng hơn, nhưng thùng trượt xoay trong tay 17° (thay vì 8°) và thân vào sâu tới 41 cm (thay vì 36): KHÔNG dùng.
`experiment_step_rate/`: như trên + nhịp bước ×1,25 + báo tốc độ khớp cho động cơ (cần cả `dock_env.py` trong đó). Khe rộng nhất, nhưng policy khi đó chạy với nhịp nó chưa từng được huấn luyện: KHÔNG dùng.
