# Complete numerical results

These files hold the values behind the analyses of the paper. All were computed on the 450 validation tiles of the BRIGHT `standard_ML` split, except `held_out_events.csv`. IoU, F1 and mIoU are in percent. The relative loss of a class is `100 * (IoU paired - IoU replaced) / IoU paired`. The contrast is the relative loss of the destroyed class minus that of the damaged class, in points. An empty cell means that the value is undefined.

`m0` is the donor mapping with seed 0; `m1` to `m10` are the further mappings with seeds 1 to 10.

| File | Content |
|---|---|
| `validation_donors.csv` | Donor tile of every validation tile in each mapping |
| `replacement_per_mapping.csv` | IoU with paired and replaced SAR, losses and contrast per model and mapping |
| `replacement_same_area.csv` | The same losses, only for tiles whose donor lies in the same contiguous area |
| `replacement_bootstrap.csv` | Event-bootstrap 95 % intervals and leave-one-event-out ranges of the contrast |
| `replacement_per_event.csv` | Losses per event, from the confusion matrices summed over m1 to m10 |
| `mask_control.csv` | SAGE-RAD with the SAR content, the missing-data mask or both replaced |
| `sar_displacement.csv` | Accuracy with the SAR image shifted by 0 to 32 pixels |
| `event_correlation.csv` | Spearman correlation of event composition and event mIoU |
| `sar_path_disabled.csv` | SAGE-RAD with the output of its fusion modules replaced by the optical features |
| `label_components.csv` | Outcomes per connected label component |
| `held_out_events.csv` | Replacement test on all tiles of each held-out event, SAGE-RAD trained without that event |
