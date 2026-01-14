# Part 2: Reasoning-Based Questions

## Q1: Choosing the Right Approach

I would use **object detection** to identify whether a product is missing its label because detection allows me to both locate the product and verify the presence or absence of the label in a specific region. Since the products are visually similar except for the label, simply classifying the whole image could fail if the label is small or partially visible. Detection provides spatial awareness, making it easier to check if the label exists where it should. If detection does not perform well due to very small or reflective labels, my fallback approach would be **segmentation**, which can precisely separate label pixels from the product surface. Segmentation would help in cases where fine-grained boundary information is required.

## Q2: Debugging a Poorly Performing Model

First, I would compare training and validation loss curves to check whether the model is overfitting or underfitting. Next, I would visually inspect predictions on new factory images to identify common failure patterns, such as lighting differences or unusual camera angles. I would also check whether the training dataset distribution matches the factory environment in terms of background, brightness, and object placement. Additionally, I would create a small validation set from real factory images and measure performance separately to confirm if domain shift is the main issue. Based on findings, I would update the dataset or apply targeted augmentation.

## Q3: Accuracy vs Real Risk

In this case, accuracy is not the right metric because missing defective products can have serious safety or financial consequences. Instead, I would focus on **recall for the defective class**, since it measures how many actual defects the model successfully catches. A high recall ensures fewer defective products pass through undetected. I would also review the confusion matrix and F1-score to balance recall and precision. The evaluation metric should reflect real-world risk rather than overall correctness.

## Q4: Annotation Edge Cases

Blurry or partially visible objects should be included if such conditions realistically occur in the production environment. Keeping them in the dataset improves the model’s robustness to real-world imperfections. However, if the object is too unclear to label reliably, it may introduce noise and confuse the model during training. The trade-off is between improving real-world generalization and maintaining high-quality annotations. In cases of extreme ambiguity, assigning an “ignore” or “difficult” label is often a good compromise.

