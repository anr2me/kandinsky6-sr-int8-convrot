# Kandinsky6 SR INT8 ConvRot Loaders

Custom nodes for ComfyUI.

The nodes load the VAE and the latent upscaler of Kandinsky 6.0 VSR from three kinds of files: a bundle folder, a single file, and an INT8 ConvRot file. They convert INT8 weights to bf16 during the load. The official Kandinsky6 SR nodes then use the models in the normal way.

## Why you need these nodes

The official loaders have three limits:

- They read the weights with a strict check. An INT8 ConvRot file has extra keys, so the check fails.
- They need a folder with a `config.json` next to the weights. Single-file repackages, for example [shadwosii/Kandinsky-6.0](https://huggingface.co/shadwosii/Kandinsky-6.0), keep the config inside the file. They also keep the files in the folders `vae` and `upscale_models`. The official loaders do not find these files.
- The official hook for the transformer needs two config files on disk. A single-file transformer does not have them.

These nodes start the official loaders and change only small helper functions while the loader runs. The output types stay the same as the official types. A normal bf16 bundle also loads with these nodes.

## Requirements

- ComfyUI 0.8.0 or later. The official node pack needs this version.
- The official node pack [`kandinsky6-sr`](https://github.com/kandinskylab/kandinsky-6-sr/tree/main/comfyui). Install it first.
- A transformer file in INT8 ConvRot format. ComfyUI must support `int8_tensorwise` ConvRot weights.
- The Python packages `torch` and `safetensors`. ComfyUI installs them.

## Install

1. Install the official node pack [`kandinsky6-sr`](https://github.com/kandinskylab/kandinsky-6-sr/tree/main/comfyui). Use ComfyUI Manager (search for `kandinsky6-sr`), or follow the install steps in its README.
2. Open a terminal in the folder `ComfyUI/custom_nodes/`.
3. Clone this repository: `git clone https://github.com/anr2me/kandinsky6-sr-int8-convrot.git`
4. Download the model files. See the section "Model files".
5. Restart ComfyUI.

To update the nodes, run `git pull` in the folder `ComfyUI/custom_nodes/kandinsky6-sr-int8-convrot/`.

## Model files

You can keep the models in one of two layouts. You can use both layouts at the same time.

### Layout A: bundle folder

All model files are in one folder. The folder is inside `ComfyUI/models/diffusion_models/`. You choose the name of the folder. Use the name of the converted Hugging Face repository, for example [`Kandinsky-6.0-VSR-2.0-distilled2steps-INT8-ConvRot`](https://huggingface.co/anr2me/Kandinsky-6.0-VSR-2.0-distilled2steps-INT8-ConvRot).

The folder must have this layout:

```text
ComfyUI/models/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-INT8-ConvRot/
├── model_index.json
├── scheduler/scheduler_config.json
├── transformer/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
├── vae/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
└── latent_upscaler/
    ├── config.json
    └── diffusion_pytorch_model.safetensors
```

To download the repository into this folder, run the command below. Replace `<your-username>` with the name of the Hugging Face account that owns the converted repository.

```bash
hf download <your-username>/Kandinsky-6.0-VSR-2.0-distilled2steps-INT8-ConvRot --local-dir ComfyUI/models/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-INT8-ConvRot
```

NOTE: Do not use the folder name `Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers`. The official node pack uses this name for the original bf16 files. Its button "Download models" fills this folder. If you use the same folder, the INT8 files and the bf16 files mix. With two separate folders, you can select both sets in the node lists. Then you can compare the results.

Keep the sub-folders and the JSON files in the places that the layout shows. The nodes read each `config.json` next to its weights.

### Layout B: single files

Each model is one file. The file holds the weights, and the config is in the file header. For example, [`Kandinsky-6.0-VSR-2.0-distilled2steps-INT8-ConvRot-Repackaged`](https://huggingface.co/anr2me/Kandinsky-6.0-VSR-2.0-distilled2steps-INT8-ConvRot-Repackaged)
Put each file in the folder for its type:

| Model | Folder |
|---|---|
| Transformer | `ComfyUI/models/diffusion_models/` |
| VAE | `ComfyUI/models/vae/` |
| Latent upscaler | `ComfyUI/models/upscale_models/` |

The file name is free. The files can have INT8 ConvRot weights or bf16 weights. The loader lists a VAE file or a latent upscaler file only if the nodes find a config for it. See the section "Config files".

## Config files

Each model needs a config. The nodes use the first config that they find:

1. An **external** file next to the weights.
2. The **embedded** config in the file header. The key is `kandinsky6.component_config`. A transformer file can also have the key `kandinsky6.scheduler_config`.

The external file always has priority over the embedded config. Use this to repair a bad embedded config.

| Model | External config file |
|---|---|
| Any single file | `<file-name>.json` in the same folder. Replace `.safetensors` with `.json`. |
| File named `diffusion_pytorch_model.safetensors` | `config.json` in the same folder. The file `<file-name>.json` has priority over it. |
| Scheduler of a single-file transformer | `<file-name>.scheduler.json` in the same folder. |
| Scheduler of a bundle | `scheduler/scheduler_config.json` next to the `transformer` folder. |

Example: for the file `ComfyUI/models/vae/Kandinsky6_VSR_KVAE_bf16.safetensors`, the external config is `ComfyUI/models/vae/Kandinsky6_VSR_KVAE_bf16.json`.

To repair an embedded config:

1. Print the embedded config with the script below.
2. Correct the text.
3. Save it as the external config file.

```python
import json, struct

with open("FILE.safetensors", "rb") as f:
    header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
print(header["__metadata__"]["kandinsky6.component_config"])
```

To use the embedded config again, delete the external file. The nodes read an external file at each load. You do not need to restart ComfyUI.

If an external file has a JSON error, the nodes stop the load and name the file in the message. The nodes do not use the embedded config in this case. The model stays in the list, so you can select it and read the message.

## Transformer in one file

Load the transformer with the node `Load Diffusion Model`. After each load, the official pack reads the sampler settings of the model. It needs the transformer config and the scheduler config. These nodes give them to the official code in this order:

1. The external files (see the section "Config files").
2. The configs in the file header.

If the configs are not in the official folder layout, the nodes write them to a small cache folder in the ComfyUI temp folder. They do not write into your model folder. The official code then reads the cache folder in the normal way.

## Use

Open the example `Kandinsky 6.0 Video Super Resolution (INT8 ConvRot).json` workflow.

Alternatively:
1. Open the official Kandinsky 6.0 video super-resolution workflow.
2. Keep the node `Load Diffusion Model` for the transformer.
3. Replace `Kandinsky6 SR VAE Loader` with `Kandinsky6 SR VAE Loader (INT8 ConvRot)`.
4. Replace `Kandinsky6 SR Latent Upscaler Loader` with `Kandinsky6 SR Latent Upscaler Loader (INT8 ConvRot)`.
5. In all three loader nodes, select your model files. The lists show bundle files and single files.
6. Run the workflow.

NOTE: The official loaders show some of these files in their lists. Do not select INT8 files or single files in the official loaders. They fail.

## Node inputs

| Input | Meaning |
|---|---|
| Same inputs as the official loader | The node copies them from the official node. |
| `dequant_device` | The device for the INT8 to bf16 math. `gpu` is fast. `cpu` uses no video memory. |

If the GPU runs out of memory during the math, the node moves that tensor to the CPU. The load does not fail.

## Compatibility

- **[shadwosii/Kandinsky-6.0](https://huggingface.co/shadwosii/Kandinsky-6.0):** The VAE and latent upscaler files of this repository keep the config under the key `kandinsky6.component_config`. These nodes read this key. You do not need the patch of that repository for these two models. Load its transformer files with `Load Diffusion Model`. These nodes could not check if the transformer files have sampler settings. If the load stops with a message about a missing scheduler config, add the file `<file-name>.scheduler.json`.
- **Generation models (Lite and Pro):** These nodes do not support them. Use the official node pack [`kandinsky6`](https://github.com/kandinskylab/kandinsky-6/tree/main/comfyui).
- **Official folder bundles:** They load as before.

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
- The nodes depend on internal names of the official node pack. These names are `_model_files`, `_full_model_path`, `_diffusers_config`, `kvae_architecture` and `lu_bank_conf_from_component` in the nodes module. They also include `safetensors_load_file` in the VAE module, `resolve_lu_state_dict` in the latent upscaler module, and `attach_bundle_sampling` in the register module. An update of the official node pack can change them. The nodes then stop with a message that names the missing item.
- The Conv3d INT8 format is an extension. Only these nodes and `convrot_int8_loader.py` can read it.
- The author tested the nodes only with simulated official modules. Compare the first results with the bf16 files.

## Troubleshooting

| Message or problem | Action |
|---|---|
| `The official ComfyUI node pack 'kandinsky6-sr' is not loaded` | Install the official node pack. Restart ComfyUI. |
| `Unexpected key(s) in state_dict` | You used an official loader. Use the INT8 ConvRot loader. |
| `No tensors with prefix ...` | The latent upscaler file does not contain the selected entry. Select a different scale. |
| `(external config): invalid JSON` | Correct the JSON in the named file, or delete the file to use the embedded config. |
| `scheduler_config.json is missing` | The transformer file has no scheduler config. Add the file `<file-name>.scheduler.json`. |
| A single file is not in the list | The file has no config. Add the file `<file-name>.json`. Make sure that the file is in the correct folder. Then press `R` in ComfyUI. |
| `The official node pack has no '<name>'` | The official node pack changed. Update this node pack with `git pull`. |
| Out of memory | Set `dequant_device` to `cpu`. Close other programs. |
| The loader node does not appear | Look for import errors in the ComfyUI console. |

## Files

| Path | Purpose |
|---|---|
| `nodes.py` | The two loader nodes. |
| `component_config.py` | Finds the config of a model file: external file first, then embedded. |
| `sampling_hook.py` | Gives the sampler settings of a single-file transformer to the official hook. |
| `convrot_int8_loader.py` | The INT8 ConvRot reader. It also works without ComfyUI. |
| `__init__.py` | Registers the nodes. |
| `converter/` | The notebook that converts the model files. See the next section. |

## Converter

The folder `converter/` has a notebook. It runs on free Colab and Kaggle. It converts the transformer, the VAE and the latent upscaler of Kandinsky 6.0 VSR to INT8 ConvRot, or it keeps them in bf16. It uploads the result to your Hugging Face repository. The setting `PRECISION` selects INT8 ConvRot or bf16. The setting `OUTPUT_LAYOUT` selects a bundle folder or single files with the config embedded in the file header. See `converter/README.md`.

## License

This project uses the MIT License. See the file [LICENSE](LICENSE).

The logic that builds the latent upscaler bank in `nodes.py` follows the official node pack [`kandinsky6-sr`](https://github.com/kandinskylab/kandinsky-6-sr/tree/main/comfyui). That node pack also uses the MIT License (Copyright (c) 2026 kandinskylab). The Kandinsky 6.0 VSR model weights are from [Kandinsky Lab](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers). They are also under the MIT license. ComfyUI has its own license. See the [ComfyUI repository](https://github.com/comfyanonymous/ComfyUI).

## Credits

- Kandinsky 6.0 Video SR models and the official nodes: [Kandinsky Lab](https://github.com/kandinskylab/kandinsky-6-sr).
- ConvRot method: [arXiv 2512.03673](https://arxiv.org/abs/2512.03673).
- Weight format: the `int8_tensorwise` convention of [Comfy-Org comfy-quants](https://github.com/Comfy-Org/comfy-quants).
- Single-file layout and the key `kandinsky6.component_config`: [shadwosii/Kandinsky-6.0](https://huggingface.co/shadwosii/Kandinsky-6.0).

Source code: <https://github.com/anr2me/kandinsky6-sr-int8-convrot>
