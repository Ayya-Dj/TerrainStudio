# Terrain Studio

Terrain Studio is a final-year project built for "Development of Text Guided Heightmap Generation Using Low Rank Adaptation for Terrain Prototyping" that turns short terrain descriptions into 512 x 512, 16-bit PNG heightmaps. Choose a preset or enter a supported description such as `mountains, high elevation, steep slopes, rugged, strong relief`. The app shows the heightmap alongside an interactive 3D preview, checks how closely the terrain matches the description, and saves the image and generation settings.

The project uses low-rank adaptation (LoRA) to fine-tune Stable Diffusion on real elevation data. The experiments compare the fine-tuned models with their original versions and measure generation speed and 3D preview rendering time.

## Sample files and full downloads

**This submission includes only samples of the larger datasets and experiment files.** For example, the [dataset summary](implementation/data/dataset-summary.md) and manifest cover all 2,000 heightmaps, while `implementation/data/samples/` contains five. The experiment summaries also refer to runs and checkpoints omitted from this folder.

You can try the app with the tester package below. To repeat the training or review the full evaluations, extract the relevant Google Drive archives into `implementation/`. Each archive includes its own top-level folder.

| Full files | Google Drive |
| --- | --- |
| `data.rar` includes source tiles, processed heightmaps and review images | [Download the dataset][dataset] |
| `training.rar` includes training runs, logs and LoRA checkpoints | [Download the training files][training] |
| `evaluations.rar` includes model comparisons and their generated heightmaps | [Download the evaluations][results] |

These downloads are large. The dataset is 30.25 GiB, the training files are 7.41 GiB and the results are 9.31 GiB, for a total of **46.97 GiB (50.43 GB)**.

**I will keep the files on Google Drive for two months after submission.** Please download any files you need within that period.

[dataset]: https://drive.google.com/file/d/1qsG3i9ilO4TduwVjC5HxsnMyLB2SeVmB/view?usp=sharing
[training]: https://drive.google.com/file/d/1A1bRIX1-_e8tkflr9CiPj1Enxj0Abs-X/view?usp=sharing
[results]: https://drive.google.com/file/d/11_UzApFGO5oi3PiuWiMO5ezrQuEXP21i/view?usp=sharing

## Try Terrain Studio

1. Extract [Terrain-Studio.zip](tester-package/Terrain-Studio.zip) to a local folder on Windows.
2. Read `READ-ME-FIRST.txt` and double-click `Start.bat` in the extracted folder. The first launch downloads the runtime, dependencies and base model.
3. When the app opens in your browser, choose a preset and click **Generate Terrain**. Each result is saved in `app/outputs/`.

## Folder guide

| Folder | Contents |
| --- | --- |
| [implementation](implementation/) | Application source, dataset preparation, training, evaluation and benchmark scripts, plus the selected LoRA checkpoint |
| [experiments](experiments/) | Batch scripts, run records and [comparison tables](experiments/evaluation-summary.md) |
| [tester-package](tester-package/) | Windows testing package and setup instructions |
| [UAT-data](UAT-data/) | Terrain outputs from three testers. Signed forms are kept private. |

## Evaluation and benchmark samples

The [sample evaluation](implementation/evaluations/comparison-20261203-102451/summary.md) compares Stable Diffusion 1.5 with and without the LoRA used by the app (run `20261202-145243`, epoch 20).

The [benchmark folder](implementation/benchmark/) contains the speed tests and [render timings](implementation/benchmark/render-test/render-times.csv). The 100 original terrain folders listed in [terrains.csv](implementation/benchmark/render-test/terrains.csv) are omitted from this repository and the Drive archives. The render test can generate them again from the saved prompts and seeds.

See [DATA-SOURCES.txt](implementation/DATA-SOURCES.txt) for Copernicus DEM and ESA WorldCover credits and licence information.
