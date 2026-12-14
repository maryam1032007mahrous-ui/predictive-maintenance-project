# How to run (Windows PowerShell)

Everything stays inside the project folder. Never install packages globally.

```powershell
cd predictive-maintenance
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\train_mafaulda.py          # retrain so model files match YOUR scikit-learn
python src\inference.py --shadow      # MaFaulDa playback: continue -> WOULD WARN -> WOULD STOP
python -m streamlit run app.py        # open the manager app
```

If PowerShell blocks the activate script: `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again.

Train a motor without the app:

```powershell
python tests\make_test_upload.py tests\fixtures      # generated test fixtures (plumbing only)
python src\train_uploaded.py tests\fixtures\csv_1khz_with_labels.zip --name "Test motor" --profile prototype
```

Live mode bench test (no hardware, plumbing only), inside a bundle folder:

```powershell
python inference.py --shadow --live fake --speed 0 --limit 50
```

Rebuild features from raw MaFaulDa (optional, needs internet and about 1.9 GB):
`python src\download_mafaulda_portion.py`

Versions used for the shipped models: Python 3.13, scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.5.
Model files are tied to the scikit-learn version, so retrain after installing.
