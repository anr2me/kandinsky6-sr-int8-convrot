# Converter

This folder has the notebook `kandinsky_vsr_int8_convrot.ipynb`. It converts the model files of Kandinsky 6.0 VSR 2.0 to INT8 ConvRot.

## What the notebook does

1. It reads the tensor names of the source model and shows a plan. No weight is downloaded in this step.
2. It converts the transformer, the VAE and the latent upscaler. It checks each result against the source.
3. It writes the weights and a model card. In the `bundle` layout it also writes the configuration files, the scheduler and the file `convrot_int8_loader.py`. In the `single_file` layout, the configs are inside the weight files.
4. It uploads all files to your Hugging Face repository.

The ComfyUI nodes are not part of the upload. Users install the nodes from <https://github.com/anr2me/kandinsky6-sr-int8-convrot>.

## Requirements

- A free Colab or Kaggle session. A GPU is optional.
- A Hugging Face token with write access.
- About 17.5 GB of download space. The output is about 9 GB.

WARNING: Kaggle allows 20 GB in the working folder. Do not save other large files there.

## Output layouts

Set `OUTPUT_LAYOUT` in the settings cell. There are two layouts.

| Layout | Result |
|---|---|
| `bundle` (default) | The Diffusers folders: `transformer/`, `vae/`, `latent_upscaler/`, `scheduler/` and `model_index.json`. This is the layout of the original model. It also works with Diffusers. |
| `single_file` | One file for each model, in the folder layout of `ComfyUI/models/`: `diffusion_models/`, `vae/` and `upscale_models/`. Each file has its config in the safetensors header. |

In the `single_file` layout, each file has the key `kandinsky6.component_config`. This is the same key as in the single-file repackages of [shadwosii/Kandinsky-6.0](https://huggingface.co/shadwosii/Kandinsky-6.0). The transformer file also has the key `kandinsky6.scheduler_config`. This second key is an addition of this converter. It holds the sampler settings that the official pack reads after the transformer load.

The converter checks that each embedded config is stored correctly. The names of the files are in `SINGLE_FILE_NAMES`.

NOTE: The official nodes alone cannot read the INT8 weights. The loader nodes of the [node repository](https://github.com/anr2me/kandinsky6-sr-int8-convrot) read both layouts. They do not need a patch of the official nodes. An external config file next to a model file has priority over the embedded config.

## Procedure

1. Save the token as the secret `HF_TOKEN` in Colab or Kaggle. On Kaggle, turn on internet access. On Kaggle, also attach the secret to the notebook: open Add-ons, then Secrets, and switch on `HF_TOKEN` for this notebook. A secret that is not attached cannot be read. The name is case-sensitive.
2. Open the notebook.
3. Set `TARGET_REPO` and `OUTPUT_LAYOUT` in the settings cell.
4. Run the cells in order.
5. Read the result of the dry-run cell. Make sure that the transformer shows quantized tensors.
6. If the dry run shows no quantized tensors, change the `include` and `exclude` patterns. Run the dry-run cell again.
7. Run the remaining cells. Wait for the upload to finish.

## Settings

| Setting | Meaning |
|---|---|
| `GROUP_SIZE` | Size of the rotation group. The default is 256. |
| `GROUP_FALLBACKS` | Smaller groups for layers that 256 does not divide. The default is none. Those layers stay in bf16. |
| `MAX_REL_ERR` | Error limit. A layer above the limit stays in bf16. |
| `COMPONENTS` | The patterns that select the layers. Set `enabled=False` to keep a component without change. |
| `OUTPUT_LAYOUT` | `bundle` or `single_file`. See the section "Output layouts". |
| `SINGLE_FILE_NAMES` | The file names of the `single_file` layout. The first folder of each name is the sub-folder of `ComfyUI/models/`. |

## Limits

The author did not run this notebook with the real model files. Compare the first results with the original bf16 files. Check the VAE with extra care.
