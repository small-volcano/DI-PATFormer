# Training protocol

Use one cohort per run. The loader reads ECG and PPG from the first two channels of the PulseDB HDF5 signal array and reads the supplied SBP and DBP fields as absolute pressure targets. Each stream starts with instance normalization. Continuous demographics are standardized using the supplied development file. The loader holds the development waveforms in RAM.

The seed controls initialization and a 90:10 random split of development windows. This validation split can include the same participants on both sides. The optimizer is AdamW with a learning rate of 0.0001 and weight decay of 0.00001. Cosine decay ends at 0.000001. The objective averages absolute errors over both pressure targets. The default microbatch size of 32 and four accumulation steps give an effective full batch of 128. The model retains the parameter names of the archived training implementation.

For the two additional VitalDB runs, add `--epochs 80 --patience 15 --seed 42` or `--epochs 80 --patience 15 --seed 123` to the VitalDB training command and choose a distinct output directory. CUDA devices supporting bfloat16 use mixed precision. The CPU path uses float32.
