# On-robot low-level probes (R1 AIR, root SSH)

Run ON the robot (Python 3.8 and Unitree's own DDS wrapper and IDL from `r1_arm_example`):

```bash
scp tools/onrobot_lowlevel/*.py root@<robot>:/root/r1exp/
ssh root@<robot> 'cd /root/r1exp && export CYCLONEDDS_URI=/unitree/etc/cyclonedds_noshm.xml \
  LD_LIBRARY_PATH=/unitree/module/r1_arm_example/lib; python3 rates.py'
```

| Script | What it does | Moves the robot? |
|---|---|---|
| `lowlib.py` | DDS helpers, `rt/lowcmd` CRC (CRC-32/MPEG-2 over the packed LowCmd_, checked against Unitree's `crc32`), raw `rt/api/<name>` calls | no |
| `rates.py` | `rt/lowcmd` / `rt/lowstate` rates, leg q and torque | no |
| `crccheck.py`, `crcself.py` | our CRC vs the controller's lowcmd, our CRC vs Unitree's | no |
| `switcher.py check\|release\|select ai` | motion switcher: 1001 check, 1003 release (Debug Mode, controller off), 1002 select | release/select change modes |
| `legtest.py [--dry-run]` | Debug Mode leg moves at 200 Hz with abort limits (knees +0.3 rad, left hip -0.2 rad) | yes (hanging only) |
| `combo.py` | the remote's Debug Mode combo emulated on `rt/wirelesscontroller` | intended to |
| `native_check.py` | Rust carving kernel vs NumPy on the robot | no |

Results of 2026-11-03: docs/robot.md, "Low-level leg control on the AIR".
