# Unreal NNE ONNX Runtime CUDA

This is a plugin for Unreal Engine 5.8 that runs MetaHuman's face tracker on an NVIDIA card in Linux, without any changes to the engine. It does that with an NNE runtime of its own called `NNERuntimeORTCuda`. As far as the tracker can tell it's an ordinary CPU runtime, so it hands over its tensors on the CPU like it always does, and the ONNX graph gets run by ONNX Runtime's CUDA provider.

So far it's only for Linux x86_64, and it uses ONNX Runtime 1.24.3, CUDA 12.8 and cuDNN 9.8. There are newer versions of cuDNN but they've dropped Pascal, and we want it to keep working on a GTX 1070.

## Install third-party files

Run:

```sh
./Scripts/install-onnxruntime-cuda.sh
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

MetaHuman will tell you that it's `using CPU runtime (NNERuntimeORTCuda)`, which
looks like it hasn't worked. It has. The tensors do start out on the CPU, and
that's all it means by that. ONNX Runtime copies them over and the network runs on
the card. It's the name in the brackets that you want to see.

There's more to do if you're packaging a game. The MetaHuman models in UE 5.8 only get cooked for Epic's CPU and DirectML runtimes, so you'd have to copy them, or change their targets, and add `NNERuntimeORTCuda`. You don't have to do that in the editor. The original ONNX is still in there and we read it straight out of the asset.

You can import an ONNX model that has its weights in separate files. They're saved with it in the model data and they load with it too. In 0.1.0 there wasn't anywhere to put them, so anything from that version is built again when you import it.

## Related plugin

[Linux Video Capture Media](https://github.com/overyonder/unreal-linux-v4l2-media)
gets the picture from your webcam into MetaHuman Video Live Link on Linux. You'll
want both if you're doing this live, that one for the camera and this one for
the face tracking.
