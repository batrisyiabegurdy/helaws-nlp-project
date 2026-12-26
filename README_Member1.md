# HeLaws — Member 1 final submission folder

**Scope:** bilingual document-based Malaysian legal QA. Answers are grounded in supplied versions, not certified current law. Member 1 covers acquisition, processing, retrieval and evaluation. LLM generation/comparison and answer assessment are the other members’ work.

## What to use for the report
- `Report/Member1_Report_4pages.docx`: four-page contribution, with the literature review on page 1. Insert into the group's report as appropriate.
- `Report/Literature_Review_1page.docx`: duplicate standalone literature section for easy merging; do NOT count it as a fifth report page.
- `Report/Appendices.docx`: detailed tables, references, settings, validation and error analysis; keep outside the four-page main text if the lecturer permits appendices.

## Folder guide
- `Dataset/`: source snapshot, original preprocessing results, frozen retrieval artifacts and evaluation benchmark. Full original Hugging Face article text is obtainable at the pinned revision using the optional download script; it was not separately exported locally.
- `Code/`: three logical modules (01 acquisition/EDA; 02 preprocessing and source verification; 03 embedding/retrieval and evaluation). Five complete notebooks include runnable source and saved outputs from the original experiments. Supporting verification scripts are in Code/Verification.
- `Results/`: actual EDA, preprocessing and retrieval results, original Stage 08 and Stage 09 ZIP exports, independent recomputation and verification.
- `Dataset/04_evaluation/`: shared evaluation inputs. Use `shared_llm_context_top5.jsonl` for generation and reserve `test_questions.csv` and `reference_evidence.csv` for evaluation only. No separate member packages are needed.
- `Appendix/`: earlier development evidence and original supporting reports; not required for day-to-day execution.

## Run instructions (only if reproducing)
1. `Code/01_Data_Acquisition_EDA.ipynb`: CPU; pinned HF revision; output EDA.
2. `Code/02_Preprocessing/01_Reconstruct_and_Screen.ipynb`: CPU; run from pinned HF corpus. `02_Source_Integrity_Audit.ipynb` checks the existing original Stage 07 ZIP.
3. `Code/03_Embedding_Retrieval/01_Build_Index_and_Development_Check.ipynb`: T4 GPU; use the EXACT archived `Dataset/02_preprocessing/helaws_stage07_results.zip`. It reconstructs the final frozen corpus and builds the index.
4. `Code/03_Embedding_Retrieval/02_Formal_Retrieval_Evaluation.ipynb`: CPU/GPU; upload the EXACT archived `Dataset/03_retrieval/helaws_stage08_retrieval_artifacts.zip`. The questions are loaded from `Dataset/05_run_inputs/run_inputs.zip`. No embedding regeneration needed.
5. `python Code/Verification/audit_index.py` and `python Code/Verification/audit_evaluation.py` audit existing exports without BGE-M3 inference; install numpy and pandas locally if needed.

The completed Colab exports are supplied. No rerun is required for the current results or fixed-context LLM comparison. The simplified notebooks mount Google Drive and load external inputs from `Dataset/05_run_inputs/run_inputs.zip`. Each notebook includes genuine static outputs retained from its original Colab run. Cells changed after execution are marked; the original Colab link is recorded in each notebook. The refactored notebooks have not been rerun end-to-end. Exact archive fingerprints are intentional; a newly regenerated ZIP may have different timestamps and fail the original archive gate even with equivalent contents.

## Reproducibility and limitations
Original results retained unmodified. Member 1 reports completing human review of the benchmark after AI-assisted drafting and source checks. The current benchmark records this review. The original run archive retains its historical review-status metadata; it is not rewritten. Gold content matches the later benchmark. Folder organization, external-input loading, and the audit path correction are packaging changes, not new experiments. Model inference was not rerun locally. Record AI assistance in the course declaration according to actual usage and lecturer requirements. Keep this package within the coursework group unless source usage and redistribution terms are checked.
