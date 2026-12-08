# KPPatent-ZH: Chinese Patent Keyphrase Extraction and Recognition

This repository contains the dataset and code for the Chinese patent keyphrase prediction and recognition tasks, as presented in our work: **KPPatent-ZH: a new dataset and benchmarking study for keyphrase prediction in Chinese patent domain​**.

The project introduces ​**KPPatent-ZH**​, a specialized dataset for evaluating keyphrase prediction performance in the technical domain of Chinese patent documents.

## 📁 Project Structure

The repository is organized into two main directories: `data` and `code`.

| Directory   | Description                                                                                                              |
| ------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `data/` | Contains all raw and processed datasets, along with model outputs.                                                       |
| `code/` | Contains all necessary scripts for both keyphrase prediction and recognition tasks, plus configuration files. |

## 📊 Data Directory (`data/`)

This folder contains all data files essential for reproducing our experiments:

* **original_data:** The ready_to_use data).
* **Keyphrase Prediction Data:** Processed data formatted for the keyphrase prediction task (e.g., training, validation, and testing splits).
* **Keyphrase Recognition Data:** Data specifically curated for the discriminative tasks, including the **Single-Choice Question (SCQ), True/False (TF), and Multiple-Choice Question (MCQ)** sets with hard negative keyphrases. 

## 💻 Code Directory (`code/`)

This folder holds the scripts required to run and replicate the experiments:

* **prediction:** Scripts for running both the extractive and generative **keyphrase prediction** task.
* **recognition:** Code for the **keyphrase recognition** (SCQ/TF/MCQ) tasks. 


## License & Data Compliance

- **Patent text fields.** The title, abstract, and claims segments used as model inputs are original patent text extracted from the source files and converted into plain-text fields; their content is not modified. The terms of the CNIPA platform ([https://pss-system.cponline.cnipa.gov.cn/notice](https://pss-system.cponline.cnipa.gov.cn/notice)) state that commercial reproduction in the original form is not allowed, and they do not explicitly grant the right to redistribute the content. To remain consistent with these terms, this part is released only for non-commercial academic research and reproducibility, under the CC BY-NC 4.0 license, and users must also comply with the CNIPA terms of use.
- **Reference keyphrases and patent identifiers.** From the examiner search reports we only extract the keyphrase lists and the patent identifiers; no other content of the reports is redistributed. The keyphrases are filtered, tokenized, deduplicated, and merged with the other fields of the dataset, and are released as derived annotations under the CC BY 4.0 license.
- **Code and model configurations.** Source code for LLM fine-tuning, inference, and the evaluation metrics (SemF1, F1@K, and F1@M), together with the model and inference configurations required to reproduce the experiments, are released under the MIT license.
- **Experimental outputs.** Model prediction outputs and evaluation results supporting the tables and analyses in this paper are released under the CC BY 4.0 license.
- **Usage & Disclaimer**: The underlying patent records originate from the Patent Search and Analysis System of the China National Intellectual Property Administration (CNIPA), whose terms permit non-commercial use and do not allow commercial reproduction in the original form. We do not mirror the raw files of the portal. Because the source terms do not explicitly address the redistribution of extracted text, we restrict the release of the patent text fields to non-commercial academic use, and we do not claim that this redistribution is unrestricted. Researchers who need unmodified CNIPA records should obtain them directly from the official CNIPA platform in accordance with its terms of use. 


## 🙏 Acknowledgements

We sincerely thank the developers of the following outstanding open-source projects, which were instrumental in our research and evaluation:

* **KeyLLM:** A minimal method for keyword extraction with Large Language Models (LLM).
  * **URL:** [https://maartengr.github.io/KeyBERT/guides/keyllm.html#1-create-keywords-with-keyllm](https://maartengr.github.io/KeyBERT/guides/keyllm.html#1-create-keywords-with-keyllm "null")
* **pke-zh:** Python Keyphrase Extraction for zh(chinese).
  * **URL:** [https://github.com/shibing624/pke\_zh](https://github.com/shibing624/pke_zh "null")
* **KPEval:** KPEval is a toolkit for evaluating keyphrase related systems.
  * **URL:** [https://github.com/uclanlp/KPEval](https://github.com/uclanlp/KPEval "null")


