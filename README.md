# Paper iEEG Word-Decoding Pipeline v2

This delivery keeps the original module boundaries and behavior. Architecture searches are not consolidated: `transformer_arch_search.py` and `adversarial_arch_search.py` remain separate.

## Files

- `preprocessing.py`: subject loading, channel selection, ICA helpers.
- `utils.py`: original high-gamma and feature-stacking helpers used by preprocessing.
- `word_by_word_model.py`: single-subject segment extraction and baseline model.
- `word_pooled_model.py`: multi-subject pooling and GroupKFold pooled baseline.
- `word_sequential_model.py`: sequential decoder.
- `transformer_word_decoder.py`: transformer decoder and story n-gram fusion.
- `adversarial_word_decoder.py`: adversarial/DANN decoder.
- `story_ngram_blind.py`: blind autoregressive n-gram rescoring.
- `dutch_ngram_comparison.py`: Dutch n-gram comparison utilities.
- `transformer_arch_search.py`: transformer architecture search.
- `adversarial_arch_search.py`: adversarial architecture search.
- `paper_pipeline_clean.ipynb`: cleaned runner notebook with minimal markdown and no outputs.

## What was reduced

Removed duplicate notebooks, generated wrappers, `__init__.py`, and the consolidated `architecture_search.py`. Demo `if __name__ == "__main__"` blocks were removed from modules; callable classes/functions are preserved.

## Still needed

Raw BIDS/iEEG data, audio, annotation TSVs, and external project modules used by `preprocessing.py`: `MelFilterBank.py`, `WaveGlow_functions.py`, and `config.py`. For paper submission, freeze exact package versions and record random seeds plus the final subject inclusion list.
