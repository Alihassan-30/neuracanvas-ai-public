# Generation path

```text
Local AFHQ train split → WSL2 TensorFlow trainer → gan_generator.keras
                                                        ↓
Browser → local React studio → FastAPI → Keras generator → RGB PNG
```

The generator uses built-in Keras layers. Its native archive carries the architecture, learned weights and `assets/neuracanvas.json` with the versioned input and output contract. Training and inference import the same contract module. At startup the API checks the embedded contract, loads the model with `keras.models.load_model(..., compile=False)`, and verifies the input and output signatures. The studio obtains class names and image size from the API.

For each request the server creates float32 noise with a seed-local NumPy random generator, runs the model in inference mode and reverses the training pixel scale. During export the trainer also evaluates one fixed input per class on CPU and embeds the float32 output in the archive. The independent verifier checks the reloaded CPU output with absolute and relative tolerances of 1e-5.

The API reads local files and serves the React build over loopback. Distribution requires the inference environment, built frontend, application source and trained generator. Training data and CUDA libraries are training-machine dependencies.

## Deployment acceptance

### Pilot verification on 12 December 2026

| Check | Observed result |
| --- | --- |
| Ubuntu on WSL2, RTX 3070 Ti | Trained 12 epochs, 768 AFHQ training images, batch size 32, seed 3070. TensorFlow 2.21.0 and Keras 3.16.0. |
| Reload in a separate CPU inference environment | All three fixed-input predictions matched their pre-export CPU references. Maximum absolute error was 0.0. |
| Offline API | With only loopback available and CUDA hidden, FastAPI served the built studio and returned repeatable 64 × 64 RGB PNGs for all three classes. |
| React studio | Production build passed on the Windows desktop. Chrome on that desktop selected dog, submitted seed 42 and displayed the PNG served by WSL2. |
| Native Windows desktop inference | Windows Application Control blocked a TensorFlow DLL during import. |
| MacBook Air M5 and ThinkPad X1 Yoga | Actual device acceptance is pending, including the optional Metal profile. |

The pilot archive has SHA-256 `983d42cb56d2fc0a98d8e7991e1e872a37647cae26af5225af08c25857d0b29d`. Its purpose is to verify the training and deployment pipeline. Image quality requires a separate evaluation.

### Target-machine checks

On each target machine, load the same pilot or release archive, generate each class on CPU and compare fixed-input predictions with the training reference within tolerance. Then open the built studio, generate and save a fresh PNG with internet access disabled. Record the machine, OS, package versions and artifact digest with the result. Verify the optional Metal environment separately. Device-specific launch instructions belong to this deployment phase.
