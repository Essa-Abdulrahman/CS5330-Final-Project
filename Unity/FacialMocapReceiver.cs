using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using Newtonsoft.Json.Linq;
using UnityEngine;

/// <summary>
/// Receives facial mocap packets from Capture/face_capture.py over UDP
/// and drives a SkinnedMeshRenderer's blendshapes (expression only: head pose
/// is not used with a head-mounted camera).
/// </summary>
public class FacialMocapReceiver : MonoBehaviour
{
    [Header("Network")]
    public int listenPort = 9010;          // must match config.json network.port
    public int capturePort = 9011;         // face_capture.py control port
    public float packetTimeout = 0.5f;

    [Header("Targets")]
    public SkinnedMeshRenderer face;

    [Header("Blendshapes")]
    [Range(0f, 1f)] public float smoothing = 0.5f;   // 1 = no smoothing
    public float multiplier = 1f;

    UdpClient udp;
    Thread thread;
    volatile bool running;
    readonly object gate = new object();

    string pendingJson;
    string sessionId;
    long lastSequence = -1;
    float lastPacketTime = -999f;

    readonly Dictionary<string, int> shapeIndex = new Dictionary<string, int>();
    readonly Dictionary<string, float> smoothed = new Dictionary<string, float>();

    public bool Connected => Time.time - lastPacketTime < packetTimeout;
    public bool FaceDetected { get; private set; }
    public bool Calibrated { get; private set; }

    void Start()
    {
        BuildShapeIndex();

        udp = new UdpClient(new IPEndPoint(IPAddress.Loopback, listenPort));
        running = true;
        thread = new Thread(ReceiveLoop) { IsBackground = true };
        thread.Start();
    }

    void BuildShapeIndex()
    {
        shapeIndex.Clear();
        if (!face || !face.sharedMesh) return;

        var mesh = face.sharedMesh;
        for (int i = 0; i < mesh.blendShapeCount; i++)
        {
            // Accept names like "jawOpen" or "blendShape1.jawOpen".
            string name = mesh.GetBlendShapeName(i);
            int dot = name.LastIndexOf('.');
            if (dot >= 0) name = name.Substring(dot + 1);
            shapeIndex[name] = i;
        }
        Debug.Log($"FacialMocap: {shapeIndex.Count} blendshapes found on {face.name}");
    }

    void ReceiveLoop()
    {
        var any = new IPEndPoint(IPAddress.Any, 0);
        while (running)
        {
            try
            {
                byte[] data = udp.Receive(ref any);
                string json = Encoding.UTF8.GetString(data);
                lock (gate) pendingJson = json;   // keep only the newest
            }
            catch (SocketException) { if (!running) break; }
            catch (ObjectDisposedException) { break; }
        }
    }

    void Update()
    {
        string json;
        lock (gate) { json = pendingJson; pendingJson = null; }

        if (json != null) ApplyPacket(json);

        if (!Connected && FaceDetected)
        {
            FaceDetected = false;
            ResetPose();
        }
    }

    void ApplyPacket(string json)
    {
        JObject packet;
        try { packet = JObject.Parse(json); }
        catch (Exception) { return; }

        string session = (string)packet["sessionId"];
        long sequence = (long?)packet["sequence"] ?? -1;

        if (session != sessionId)
        {
            sessionId = session;
            lastSequence = -1;
            smoothed.Clear();
        }
        if (sequence <= lastSequence) return;
        lastSequence = sequence;
        lastPacketTime = Time.time;

        FaceDetected = (bool?)packet["faceDetected"] ?? false;
        Calibrated = (bool?)packet["calibrated"] ?? false;

        if (!FaceDetected) { ResetPose(); return; }

        ApplyBlendshapes(packet["blendshapes"] as JObject);
    }

    void ApplyBlendshapes(JObject shapes)
    {
        if (shapes == null || !face) return;

        foreach (var kv in shapes)
        {
            if (!shapeIndex.TryGetValue(kv.Key, out int index)) continue;

            float target = Mathf.Clamp01((float)kv.Value * multiplier);
            float previous = smoothed.TryGetValue(kv.Key, out float p) ? p : target;
            float value = Mathf.Lerp(previous, target, smoothing);
            smoothed[kv.Key] = value;

            face.SetBlendShapeWeight(index, value * 100f);   // Unity uses 0-100
        }
    }

    void ResetPose()
    {
        smoothed.Clear();
        if (face)
            foreach (int i in shapeIndex.Values) face.SetBlendShapeWeight(i, 0f);
    }

    /// <summary>Ask the capture script to recapture the neutral face.</summary>
    [ContextMenu("Calibrate")]
    public void Calibrate()
    {
        using (var client = new UdpClient())
        {
            byte[] msg = Encoding.UTF8.GetBytes("{\"command\":\"calibrate\"}");
            client.Send(msg, msg.Length, "127.0.0.1", capturePort);
        }
    }

    void OnDestroy()
    {
        running = false;
        try { udp?.Close(); } catch { }
        thread?.Join(200);
    }
}
