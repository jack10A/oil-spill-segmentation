# Experiment summary

Best checkpoint rule: maximise `0.5 * validation mIoU + 0.5 * mean Dice(oil, look-alike, ships)`; early stopping patience is stated per experiment. The official test split is evaluated once per final model.

| experiment              | status        | model         | loss       | augmentation   | fine_tuning    |   best_epoch |   val_miou |   test_miou |   test_pixel_accuracy |   test_dice_oil |   test_dice_lookalike |   test_dice_ships |   test_dice_land |
|:------------------------|:--------------|:--------------|:-----------|:---------------|:---------------|-------------:|-----------:|------------:|----------------------:|----------------:|----------------------:|------------------:|-----------------:|
| unet_ce_dice            | completed     | unet          | ce_dice    | standard       | scratch        |           54 |     0.5718 |      0.5688 |                0.9276 |          0.645  |                0.5577 |            0.2264 |           0.9633 |
| unet_focal_dice         | completed     | unet          | focal_dice | standard       | scratch        |           54 |     0.6635 |      0.6533 |                0.9414 |          0.6527 |                0.5757 |            0.6663 |           0.9683 |
| deeplab_head_ce_dice    | early_stopped | deeplabv3plus | ce_dice    | standard       | frozen->layer4 |           13 |     0.6286 |      0.6108 |                0.9376 |          0.6608 |                0.6099 |            0.4087 |           0.964  |
| deeplab_full_ce_dice    | completed     | deeplabv3plus | ce_dice    | standard       | full           |           28 |     0.6473 |      0.6172 |                0.9486 |          0.6701 |                0.6503 |            0.3488 |           0.9704 |
| deeplab_full_focal_dice | time_budget   | deeplabv3plus | focal_dice | strong         | full           |           33 |     0.7042 |      0.6757 |                0.9513 |          0.695  |                0.6509 |            0.6288 |           0.9773 |

See `per_class_test.csv` for per-class IoU/Dice/precision/recall.