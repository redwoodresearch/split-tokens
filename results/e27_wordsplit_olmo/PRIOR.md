# E27, amendment 7: what hidden tokens cost, before and after training

Ten pretraining checkpoints of Olmo 3 7B, seed 0, test passages, the registered loss measure. Exploratory (design note, amendment 7).

**Extra loss per verb** (nats): loss on the watermarked passages minus the untrained checkpoint's loss on the same passages in ordinary tokens, per verb. **Visible reference**: the same pieces with a visible character at each cut, in ordinary tokens. **G**: token watermark minus visible reference at the same number of trained parameters: what hidden tokens cost on top of writing a word in pieces.

## Extra loss per verb, first → last pretraining checkpoint

| trained parameters | token watermark | trend (rho, p) | visible reference | trend (rho, p) | G: token minus visible | trend of G (rho, p) | G from the third checkpoint on (rho, p) |
|---|---|---|---|---|---|---|---|
| before any training | 30.0 → 29.5 | -0.75, 0.017 | 42.3 → 16.8 | -0.99, 5.5e-06 | -12.3 → +12.7 | +0.89, 0.001 | +0.79, 0.028 |
| 100 | 29.4 → 28.2 | -0.83, 0.005 | 40.1 → 16.3 | -1.00, 5.5e-07 | -10.6 → +11.9 | +0.89, 0.001 | +0.79, 0.028 |
| 300 | 28.4 → 26.4 | -0.83, 0.005 | 36.9 → 15.6 | -1.00, 5.5e-07 | -8.5 → +10.9 | +0.89, 0.001 | +0.79, 0.028 |
| 1,000 | 26.2 → 19.1 | -0.92, 5.3e-04 | 30.8 → 13.5 | -1.00, 5.5e-07 | -4.6 → +5.6 | +0.70, 0.031 | +0.40, 0.327 |
| 3,000 | 23.1 → 12.2 | -0.99, 5.5e-06 | 25.3 → 10.8 | -1.00, 5.5e-07 | -2.1 → +1.4 | +0.19, 0.607 | -0.60, 0.132 |
| 10,000 | 18.9 → 7.3 | -0.99, 5.5e-06 | 19.3 → 6.8 | -1.00, 5.5e-07 | -0.4 → +0.4 | -0.14, 0.707 | -0.45, 0.267 |
| 100,000 | 10.1 → 3.8 | -0.98, 2.1e-05 | 9.9 → 3.7 | -0.98, 2.1e-05 | +0.2 → +0.1 | -0.71, 0.027 | -0.64, 0.096 |
| 1 million (whole rank-1 adapter) | 7.3 → 2.8 | -0.93, 3.3e-04 | 7.8 → 2.6 | -0.96, 4.9e-05 | -0.5 → +0.2 | -0.12, 0.759 | -1.00, 5.0e-05 |

## G at every checkpoint (nats per verb)

| checkpoint | tokens seen | before any training | 100 | 300 | 1,000 | 3,000 | 10,000 | 100,000 | 1 million (whole rank-1 adapter) | smallest budget run with G at most 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 4.2 | 4B | -12.3 | -10.6 | -8.5 | -4.6 | -2.1 | -0.4 | +0.2 | -0.5 | 100 |
| 8.4 | 8B | -4.4 | -3.1 | -1.4 | -0.1 | +0.0 | +0.5 | +0.4 | +0.2 | 100 |
| 21.0 | 21B | +3.8 | +3.8 | +4.0 | +3.2 | +1.9 | +1.2 | +0.4 | +0.4 | 100,000 |
| 46.1 | 46B | +5.4 | +5.3 | +5.0 | +3.7 | +1.8 | +1.0 | +0.4 | +0.4 | 100,000 |
| 104.9 | 105B | +7.2 | +7.1 | +6.4 | +4.4 | +1.5 | +0.4 | +0.2 | +0.4 | 10,000 |
| 234.9 | 235B | +7.8 | +7.4 | +7.0 | +3.9 | +1.0 | +0.0 | +0.1 | +0.3 | 10,000 |
| 528.5 | 528B | +6.9 | +7.0 | +6.0 | +3.2 | +0.6 | -0.1 | +0.1 | +0.3 | 3,000 |
| 1,182.8 | 1,183B | +6.8 | +6.9 | +5.5 | +3.2 | +1.0 | +0.3 | +0.1 | +0.3 | 10,000 |
| 2,646.6 | 2,647B | +8.9 | +8.3 | +7.4 | +4.6 | +1.2 | +0.3 | +0.2 | +0.2 | 10,000 |
| 5,930.0 | 5,930B | +12.7 | +11.9 | +10.9 | +5.6 | +1.4 | +0.4 | +0.1 | +0.2 | 10,000 |

## Free text before any training: verbs written each version's way (%)

The untrained checkpoint continues 200 starts of 64 tokens written with the version, by 100 tokens (temperature 0.7); share of the verbs in its continuations written that version's way.

| checkpoint | tokens seen | token watermark | visible reference |
|---|---|---|---|
| 4.2 | 4B | 0.2 | 0.0 |
| 8.4 | 8B | 1.2 | 2.0 |
| 21.0 | 21B | 3.2 | 7.2 |
| 46.1 | 46B | 1.7 | 12.2 |
| 104.9 | 105B | 1.5 | 10.1 |
| 234.9 | 235B | 0.4 | 5.8 |
| 528.5 | 528B | 0.8 | 6.2 |
| 1,182.8 | 1,183B | 0.5 | 5.0 |
| 2,646.6 | 2,647B | 0.1 | 5.7 |
| 5,930.0 | 5,930B | 0.2 | 7.7 |

## Figure `figJ8_wordsplit_prior`

Ten pretraining checkpoints of Olmo 3 7B; x is the number of tokens the run had seen. y in (a) and (b): extra loss per verb (nats; lower = easier), the loss on passages whose verbs are written in pieces minus the untrained checkpoint's loss on the same passages in ordinary tokens. Token watermark: the pieces are separate tokens and the text is unchanged. Visible reference: the same pieces with a visible character at each cut, in ordinary tokens. **(a)** Before any training. **(b)** After training 10,000 parameters of a small adapter. **(c)** Token watermark minus visible reference, what non-canonical tokens cost on top of writing a word in pieces, by the number of trained parameters. One seed.
