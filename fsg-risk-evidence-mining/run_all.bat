@echo off
chcp 65001 >nul
python src\00_check_environment.py
python src\01_data_quality_report.py
python src\02_build_financial_panel.py
python src\03_build_labels.py
python src\04_build_mda_features.py
python src\05_build_news_features.py
python src\06_merge_firm_year_dataset.py
python src\07_build_mda_evidence_candidates.py
python src\08_train_baselines.py
pause
