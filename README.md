# slam_ws: Unitree G1 bê thùng giữa hai kệ, trong mô phỏng

Robot humanoid G1 (23 khớp) lấy một thùng 3 kg ở kệ A, đi qua nhà xưởng nhiều phòng hoặc hai tầng có người và xe đẩy, rồi đặt lên kệ B.
MuJoCo + ROS 2 Humble: FAST-LIO2 với Livox Mid-360 mô phỏng, Nav2, camera D435 mô phỏng đọc AprilTag.

Tất cả là **mô phỏng**, chưa chạy trên robot thật. Số đo, giới hạn, những cách đã thử mà không dùng: xem [CLAUDE.md](CLAUDE.md).

## Xem trực tiếp

```bash
sim/arms_mission_live.sh --scene multiroom --localize --nav2 --dynamic --speed 2.0 --cam track
```

## Test

```bash
venv/bin/python -m pytest sim/
```

## Cần có thêm (không nằm trong repo này)

Các đường dẫn trong mã đang viết cứng là `/home/kt/humanoid/slam_ws`: để thư mục ở nơi khác thì phải sửa.

| Thứ | Đặt ở | Commit đã dùng |
|---|---|---|
| [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) (policy đi bộ, model và lưới G1) | `../unitree_rl_gym` | `276801e` |
| [FAST_LIO](https://github.com/hku-mars/FAST_LIO), nhánh ROS 2, kèm submodule | `src/FAST_LIO` | `cc3c9e8` |
| [livox_ros_driver2](https://github.com/Livox-SDK/livox_ros_driver2) | `src/livox_ros_driver2` | `2144554` |
| [Livox-SDK2](https://github.com/Livox-SDK/Livox-SDK2) | `third_party/Livox-SDK2` | `c0796f0` |

Ubuntu 22.04, ROS 2 Humble, Nav2, OpenCV của hệ thống; Python 3.10 trong `venv/`: mujoco 3.17.0, torch 2.14.1 (CPU), numpy 1.26.4, scipy 1.11.4.

Bag ROS, vết đo và log từng lượt (~1,6 GB) cũng không nằm trong repo; `sim/results/` chỉ giữ kết quả tổng hợp.

Model robot trong `sim/*.xml` dựa trên `g1_description` của Unitree (giấy phép BSD-3-Clause: [licenses/unitree_rl_gym.txt](licenses/unitree_rl_gym.txt)).
