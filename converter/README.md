# Converter

This folder has the notebook `kandinsky_vsr_int8_convrot.ipynb`. It converts the model files of Kandinsky 6.0 VSR 2.0 to INT8 ConvRot.

## What the notebook does

1. It reads the tensor names of the source model and shows a plan. No weight is downloaded in this step.
2. It converts the transformer, the VAE and the latent upscaler. It checks each result against the source.
3. It writes the weights, the configuration files, the scheduler, a model card and the file `convrot_int8_loader.py`.
4. It uploads all files to your Hugging Face repository.

The ComfyUI nodes are not part of the upload. Users install the nodes from <https://github.com/anr2me/kandinsky6-sr-int8-convrot>.

## Requirements

- A free Colab or Kaggle session. A GPU is optional.
- A Hugging Face token with write access.
- About 17.5 GB of download space. The output is about 9 GB.

WARNING: Kaggle allows 20 GB in the working folder. Do not save other large files there.

## Procedure

1. Save the token as the secret `HF_TOKEN` in Colab or Kaggle. On Kaggle, turn on internet access.
2. Open the notebook.
3. Set `TARGET_REPO` in the settings cell.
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
| `COMPONENTS` | The patterns that select the layers. Set `enabled=False` to copy a component without change. |

## Limits

The author did not run this notebook with the real model files. Compare the first results with the original bf16 files. Check the VAE with extra care.
