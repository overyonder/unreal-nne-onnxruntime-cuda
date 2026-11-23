# Unreal NNE ONNX Runtime CUDA

This is a plugin for Unreal Engine 5.8 that runs MetaHuman's face tracker on an NVIDIA card in Linux. It does that with an NNE GPU runtime of its own called `NNERuntimeORTCuda`. Like Epic's DirectML runtime on Windows, it still takes its tensors on the CPU, and runs the ONNX graph through ONNX Runtime's CUDA provider. MetaHuman's live tracker uses it as a GPU runtime without any changes to the engine. The offline trackers check the backend's name rather than its interface, so they only follow that path if the engine is patched to check for a GPU runtime instead.

So far it's only for Linux x86_64, using ONNX Runtime 1.26.0, CUDA 12.9 and cuDNN 9.10, built against the engine's own ONNX Runtime headers (API version 24). ONNX Runtime 1.27 moved to CUDA 13 only, and newer releases of cuDNN dropped Pascal, so this is the latest combination that still works on a GTX 1070.

## Install third-party files

Point `UNREAL_ENGINE_DIRECTORY` at your engine checkout and run:

```sh
UNREAL_ENGINE_DIRECTORY=/path/to/UnrealEngine ./Scripts/install-onnxruntime-cuda.sh
```

That downloads the official packages from Microsoft and NVIDIA and checks their hashes. Epic ships its own version of ONNX Runtime with the engine, and the two can't share providers, so the script gives Microsoft's a different SONAME and they stay out of each other's way.

## Unreal project integration

It goes in your project at `Plugins/NNERuntimeORTCuda`. A symlink is fine. Once
you've turned the plugin on, add this to `Config/DefaultEngine.ini`:

```ini
[ConsoleVariables]
mh.RealtimeVideo.Backend=NNERuntimeORTCuda
mh.FaceTracker.Backend=NNERuntimeORTCuda
```

There are two because MetaHuman Video Live Link and the offline contour tracker
each have their own. It has to be `DefaultEngine.ini`. If you put them in
`Config/DefaultGame.ini` nothing happens. You'll have to restart the editor, and
if you'd already made a MetaHuman Live Link source, delete it and make another
one, because it holds on to whichever backend it was made with.

MetaHuman will log `using GPU runtime (NNERuntimeORTCuda)`. The tensor buffers still live on the CPU on the caller's side, and ONNX Runtime copies them across and runs the network on the card. Look for the name in the brackets to confirm the plugin was picked.

There's more to do if you're packaging a game. The MetaHuman models in UE 5.8 only get cooked for Epic's CPU and DirectML runtimes, so you'd have to copy them, or change their targets, and add `NNERuntimeORTCuda`. You don't have to do that in the editor. The original ONNX is still in there and we read it straight out of the asset.

You can import an ONNX model that has its weights in separate files. They're saved with it in the model data and they load with it too. In 0.1.0 there wasn't anywhere to put them, so anything from that version is built again when you import it.

## Related plugin

[Linux Video Capture Media](https://github.com/overyonder/unreal-linux-v4l2-media)
gets the picture from your webcam into MetaHuman Video Live Link on Linux. You'll
want both if you're doing this live, that one for the camera and this one for
the face tracking.
