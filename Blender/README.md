# Blender

Live preview, recording and export of the facial capture stream on a rigged head. Requires Blender 4.0+.

| File | Purpose |
|---|---|
| `face_mocap.blend` | Main scene (object `Face` with ARKit shape keys) |
| `head.blend` | Source head model |
| `facial_receiver.py` | Run from Blender's Text Editor; listens on UDP `127.0.0.1:9010` and drives the rig. Loads the three files below from the .blend's folder |
| `facial_rig.py` | Applies incoming blendshape values to shape keys using `facial_mapping.json` |
| `facial_mapping.json` | Object name, ARKit-to-shape-key map, multipliers, smoothing, recording FPS |
| `animation_recorder.py` | Records shape-key animation to keyframes |
| `facial_control_panel.py` | Add-on UI (*View3D > Sidebar > Face Mocap*): calibrate, record, stop, playback, save, reset, export FBX; sends control messages to port 9011 |
| `assets/` | Git-ignored local assets |

## Use

1. Open `face_mocap.blend` (keep the `.py` and `.json` files beside it).
2. In the Text Editor open and run `facial_control_panel.py`, then `facial_receiver.py`.
3. Start a capture script from `../Capture` (see its README).
4. Use the panel to calibrate and record; export the result with *Export Animation FBX*.

If the face object is named differently, update `objects.face` in `facial_mapping.json`.
