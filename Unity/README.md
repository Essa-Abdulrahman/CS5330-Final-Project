# Unity

`FacialMocapReceiver.cs` is a `MonoBehaviour` that receives the capture JSON packets over UDP and drives a `SkinnedMeshRenderer`'s blendshapes (expression only; head pose is unused).

## Setup

1. Create or open a Unity project and install the **Newtonsoft Json** package (`com.unity.nuget.newtonsoft-json`) via Package Manager.
2. Copy `FacialMocapReceiver.cs` into `Assets/` and add it to a GameObject.
3. Assign `face` to your character's `SkinnedMeshRenderer` (blendshape names should match ARKit names).
4. Keep `listenPort` = `network.port` (9010) and `capturePort` = `network.control_port` (9011) from `Capture/config.json`. Tune `smoothing` and `multiplier` as needed.
5. Press Play, then run a capture script from `../Capture`.

Capture-side Unity examples for OpenSeeFace are in `Capture/OpenSeeFace/Unity` and `Examples`.
