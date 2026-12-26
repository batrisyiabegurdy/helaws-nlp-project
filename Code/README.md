# Readable HeLaws notebooks

These notebooks remove embedded Base64 input data and load the same bytes from `Dataset/05_run_inputs/run_inputs.zip`. Add a shared-folder shortcut under My Drive if needed. The setup verifies input hashes. The original archive fingerprints, corpus checks, models, evaluation data and metrics are retained. Existing results are unchanged. Stage 08 ZIP is in Dataset/03_retrieval and is required for formal retrieval evaluation. Each notebook includes genuine static outputs from its original Colab experiment, with a link to the original run. Changed cells are explicitly marked and have not been re-executed. Interactive upload/download widgets and progress placeholders are omitted. Syntax and extracted input bytes were checked locally; Colab model inference was not rerun.

Run order: 01_Data_Acquisition_EDA; 01_Reconstruct_and_Screen; 02_Source_Integrity_Audit; 01_Build_Index_and_Development_Check; 02_Formal_Retrieval_Evaluation. Run only if reproducing.
