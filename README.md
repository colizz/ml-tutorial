# Machine Learning Short Exercise at CMSDAS@CERN 2026

> [!NOTE]
> **Disclaimer**
>
> This branch is a public copy of the [original GitLab repository](https://gitlab.cern.ch/cms-analysis/cmsdas/cern/short-ex-mlg) for the Machine Learning Short Exercise at CMSDAS@CERN 2026.
>
> The original tutorial materials were prepared by Sabrina Giorgetti, Congqiao Li, and Filip Bilandzija. **Part 1 (Classification with BDTs and DNNs)** and **Part 3 (Transformers)** were developed by Congqiao Li ([@colizz](https://github.com/colizz)), the owner of this GitHub repository.
>
> Some personal and internal information has been removed or anonymized for public distribution.

This is the repository for the Machine Learning Short Exercise (`short-ex-mlg`) at the CMSDAS@CERN 2026 school.

## Exercises

| Notebook | Topic |
| --- | --- |
| [`part1_bdt_dnn.ipynb`](part1_bdt_dnn.ipynb) | Classification with BDTs and DNNs |
| [`part2_regression.ipynb`](part2_regression.ipynb) | Regression |
| [`part3_transformer.ipynb`](part3_transformer.ipynb) | Transformers |

**Facilitators** — Sabrina Giorgetti, Congqiao Li and Filip Bilandzija.

# How to run

The exercises are meant to be run on [CERN SWAN](https://swan.cern.ch). You can set it up in one of two ways.

## Option 1: SWAN (recommended)

#### Open in SWAN with one click (recommended)

[![Open in SWAN](https://swanserver.web.cern.ch/swanserver/images/badge_swan_white_150.png)](https://cern.ch/swanserver/cgi-bin/go?projurl=https://gitlab.cern.ch/cms-analysis/cmsdas/cern/short-ex-mlg.git)

1. Click the button above. SWAN will ask you to configure your session. Choose these settings:

   - **Software stack:** `110 CUDA 12.5 (GPU)`
   - **User interface:** *Try the new JupyterLab interface (experimental)*

   All other options can stay at their defaults.

2. Click **Start my Session**.

![SWAN session configuration](figures/swan-config.png)

When the session starts, the repository is cloned into the `SWAN_projects` folder in your CERNBox (`/eos/user/<initial>/<username>/SWAN_projects`), and you can open the notebooks from there.

#### Clone manually

1. Open a SWAN session at <https://swan.cern.ch> with the same settings as above (`110 CUDA 12.5 (GPU)` software stack and the JupyterLab interface).
2. Open a terminal by clicking **New Terminal** (the first icon in the top-right corner).
3. Go to the EOS folder where you want to work and clone the repository:

   ```bash
   git clone https://gitlab.cern.ch/cms-analysis/cmsdas/cern/short-ex-mlg.git -b cern2026
   ```

4. Go back to the SWAN file browser and open the `short-ex-mlg` folder in your CERNBox area.
5. Open the notebooks and start the exercises.

## Option 2: lxplus-gpu 

You run JupyterLab on lxplus-gpu and open it in your laptop browser. The connection uses a **port number**: pick your own, so you don't clash with other students.

1. **On your laptop**, pick a port number and **write it down** (e.g. `8437`):

   ```bash
   echo $((RANDOM % 1000 + 8000))
   ```

   On Windows (PowerShell): `Get-Random -Minimum 8000 -Maximum 9000`

2. **On your laptop**, log in to lxplus-gpu. Replace `<PORT>` (twice) with your number and `<username>` with your CERN username. Keep this terminal open for the whole exercise.

   ```bash
   ssh -L <PORT>:localhost:<PORT> <username>@lxplus-gpu.cern.ch
   ```

3. **On lxplus-gpu**, check that a GPU is visible (it is shared, so some memory may already be in use):

   ```bash
   nvidia-smi
   ```

4. Set up the software (same stack as `110 CUDA 12.5` on SWAN). Run this **every time you log in**:

   ```bash
   source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh
   export JUPYTERLAB_DIR=/cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/share/jupyter/lab
   ```

5. Get the exercises (**first time only**; if you already cloned them on SWAN, just `cd` into that folder):

   ```bash
   cd /eos/user/<initial>/<username>/
   git clone https://gitlab.cern.ch/cms-analysis/cmsdas/cern/short-ex-mlg.git -b cern2026
   cd short-ex-mlg
   ```

6. Start JupyterLab with **the same number as in step 2**, typed out (not `$PORT`):

   ```bash
   jupyter lab --no-browser --port=<PORT> --port-retries=0
   ```

7. **On your laptop**, copy the full link printed in the terminal (`http://localhost:<PORT>/lab?token=...`) into your browser.

8. Open a notebook and check that the kernel (top-right corner) is **Python 3 (ipykernel)**. If it is not, or JupyterLab asks you to choose one, select it via **Kernel → Change Kernel…**. The device cell should then print `cuda`.