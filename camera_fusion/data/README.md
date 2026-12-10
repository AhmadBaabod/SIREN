# Data (camera model + fusion)

Datasets are not stored in git. The notebook downloads everything into `MyDrive/SIREN_student2/datasets/`.

| Dataset | Used for | Classes / size | Source | Licence |
|---|---|---|---|---|
| Emergency Vehicle Detection **v4** | Training, validation, v4 test | `16`, `emergency`, `not_emergency`; 3,610 images (3,162 / 301 / 147), 416×416. We keep `emergency` as our one class. | [Roboflow: project-sawkw/emergency-vehicle-detection-el8ej v4](https://universe.roboflow.com/project-sawkw/emergency-vehicle-detection-el8ej/dataset/4) | see the Roboflow page |
| University of Bahrain Emergency Vehicles Det **v6** | Test only (never trained on) | `ambulance_off`, `ambulance_on`, `firetruck_off`, `firetruck_on`; 1,675 images | [Roboflow: university-of-bahrain-jo5ea/emergency-vehicles-det v6](https://universe.roboflow.com/university-of-bahrain-jo5ea/emergency-vehicles-det/dataset/6) | CC BY 4.0 |
| Open Images V7 (Van, Truck, Bus) | Look-alike hard negatives: 298 in training (empty labels), 194 held out for testing. Pictures with an *Ambulance* box are removed. | via [FiftyOne](https://docs.voxel51.com/) zoo `open-images-v7` | [Open Images](https://storage.googleapis.com/openimages/web/index.html) | CC BY 2.0 (annotations CC BY 4.0) |
| ESC-50 | Stand-in siren model (folds 1–3 train, 4 val, 5 test) and the demo-clip sounds (fold 5 only) | 2,000 clips × 5 s, 50 classes incl. `siren` (40) and `engine` | [karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50) | CC BY-NC 3.0 |

Training set after adding the look-alikes: 3,460 images, 1,953 boxes, 1,756 images with no box.
