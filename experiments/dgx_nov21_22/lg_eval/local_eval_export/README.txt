Usage (on the cluster, via srun, env eeg2img_new):
  python px_eval.py <preds_dir> label=dir ...        # proxy, paired CIs vs first label
  python px_norm.py <preds_dir> p33 p34 p35          # norm / raw-vs-unit-norm test
  python lg_eval.py ...                               # large-gallery (16.7k) scorer
Inputs: NeuralBench test_predictions folders (save_test_predictions=true), symlinked by hash.
