# Financial-State-Guided Multi-Source Risk Evidence Mining for Corporate Distress Prediction

This repository contains the code for the paper:

**Financial-State-Guided Multi-Source Risk Evidence Mining for Corporate Distress Prediction**

The project studies next-year corporate distress prediction for Chinese A-share listed firms. The label is constructed from next-year ST/*ST designation and is used as a market-level corporate distress proxy. The main contribution is not a new classifier, but a financial-state-guided multi-source risk evidence mining framework that integrates structured financial variables, MD&A paragraph-level evidence, annual report tone, online financial news, and newspaper financial news.

## Data Availability

The raw datasets used in this study are from licensed commercial databases, including CSMAR and CNRDS. Due to licensing restrictions, we cannot redistribute the raw datasets, processed firm-level data, MD&A texts, news records, or intermediate files that contain proprietary content.

We provide the full preprocessing, feature construction, training, evaluation, robustness-checking, and table-generation code. Users with licensed access to the same datasets can reproduce the experiments by placing the raw files under the documented directory structure and running the scripts listed below.

## Repository Structure

```text
.
├── src/                         # preprocessing, feature construction, training, evaluation scripts
├── docs/                        # supplementary documentation
├── outputs/reports/             # optional paper-ready result tables if included
├── requirements.txt             # Python dependencies
├── README.md                    # this file
└── run_all.bat                  # optional pipeline runner