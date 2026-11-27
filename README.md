# Kandinsky6 SR INT8 ConvRot Loaders

Custom nodes for ComfyUI.

The nodes load the INT8 ConvRot VAE and latent upscaler of Kandinsky 6.0 VSR. They convert the weights to bf16 during the load. The official Kandinsky6 SR nodes then use the models in the normal way.

## Why you need these nodes

The official loaders read the VAE and the latent upscaler with a strict weight check. An INT8 ConvRot file has extra keys. The strict check rejects these keys, so the official loaders stop with an error.

These nodes start the official loaders and change only the function that reads the weight file. The output types stay the same as the official types. A normal bf16 file also loads with these nodes.

## Requirements

- ComfyUI.
- The official node pack `kandinsky6-sr`. Install it first.
- A transformer file in INT8 ConvRot format. ComfyUI must support `int8_tensorwise` ConvRot weights.
- The Python packages `torch` and `safetensors`. ComfyUI installs them.

## Install

1. Install the official node pack `kandinsky6-sr`.
2. Open a terminal in the folder `ComfyUI/custom_nodes/`.
3. Clone this repository: `git clone https://github.com/anr2me/kandinsky6-sr-int8-convrot.git`
4. Download the converted model repository into `ComfyUI/models/diffusion_models/<bundle-folder>/`.
5. Make sure that the folder has the sub-folders `transformer`, `vae`, `latent_upscaler` and `scheduler`.
6. Restart ComfyUI.

To update the nodes, run `git pull` in the folder `ComfyUI/custom_nodes/kandinsky6-sr-int8-convrot/`.

## Use

1. Open the official Kandinsky 6.0 video super-resolution workflow.
2. Keep the node `Load Diffusion Model` for the transformer. It reads the INT8 file without help.
3. Replace `Kandinsky6 SR VAE Loader` with `Kandinsky6 SR VAE Loader (INT8 ConvRot)`.
4. Replace `Kandinsky6 SR Latent Upscaler Loader` with `Kandinsky6 SR Latent Upscaler Loader (INT8 ConvRot)`.
5. Select the same files as before. The file lists are the same as the official lists.
6. Run the workflow.

NOTE: The official loaders show the INT8 files in their lists. Do not select these files in the official loaders. They fail.

## Node inputs

| Input | Meaning |
|---|---|
| Same inputs as the official loader | The node copies them from the official node. |
| `dequant_device` | The device for the INT8 to bf16 math. `gpu` is fast. `cpu` uses no video memory. |

If the GPU runs out of memory during the math, the node moves that tensor to the CPU. The load does not fail.

## Data type

The node writes the weights as bf16. The bf16 values are the best match to the original model. The official loader then selects the run data type.

- A GPU with native bf16 runs the models in bf16.
- A GPU without native bf16 runs the models in fp32. This is usual for NVIDIA GPUs older than the Ampere generation.
- A cast from bf16 to fp32 loses no data. The fp32 models use twice the memory.

The official node pack does not use fp16 for these models. These nodes do not change that. Do not force fp16.

## Memory

The load builds the model first, then it copies the weights into the model. The dequantized weights stay in memory during this step. Expect extra system memory of about the size of the bf16 weights of one model. Close other programs if the system memory is low.

## Limits

- The nodes save disk space and download time. They do not save video memory. The models run in bf16 or fp32.
- The nodes depend on the internal names of the official node pack. These names are `safetensors_load_file` in the VAE module and `resolve_lu_state_dict` in the latent upscaler module. An update of the official node pack can change them.
- The Conv3d INT8 format is an extension. Only these nodes and `convrot_int8_loader.py` can read it.
- Image quality was not compared with the original models. Compare the first results with the bf16 files.

## Troubleshooting

| Message | Action |
|---|---|
| `The official ComfyUI node pack 'kandinsky6-sr' is not loaded` | Install the official node pack. Restart ComfyUI. |
| `Unexpected key(s) in state_dict` | You used an official loader. Use the INT8 ConvRot loader. |
| `No tensors with prefix ...` | The latent upscaler file does not contain the selected entry. Select a different scale. |
| Out of memory | Set `dequant_device` to `cpu`. Close other programs. |
| The loader node does not appear | Look for import errors in the ComfyUI console. |

## Files

| Path | Purpose |
|---|---|
| `nodes.py` | The two loader nodes. |
| `convrot_int8_loader.py` | The INT8 ConvRot reader. It also works without ComfyUI. |
| `__init__.py` | Registers the nodes. |
| `converter/` | The notebook that converts the model files. See the next section. |

## Converter

The folder `converter/` has a notebook. It runs on free Colab and Kaggle. It converts the transformer, the VAE and the latent upscaler of Kandinsky 6.0 VSR to INT8 ConvRot. It uploads the result to your Hugging Face repository. See `converter/README.md`.

## Credits

- Kandinsky 6.0 Video SR models and the official nodes: Kandinsky Lab.
- ConvRot method: arXiv 2512.03673.
- Weight format: the `int8_tensorwise` convention of Comfy-Org.

Source code: <https://github.com/anr2me/kandinsky6-sr-int8-convrot>
