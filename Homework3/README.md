A description of the task and dataset
In this homework we are comparing the segmentation performance of a baseline UNET to a UNET with max pooling swapped out for a SWAHE based layer.  This homework uses 2 different sldy files.  One contains segmentation masks of alveoli and the other contains segmentation masks of myoepithelial  cells.  

Intructions
You can run a training that compares the baseline model to the SWAHE layer model with this command in your terminal:
python train_h3.py "path/to/file.sldy" --mask 1 --z-range 40 221
There is a different file called train flag explanation so you can see all the different training choices you have
Every training run is given a folder and the training and validation plots can be seen in loss_curves.png.
This command runs the prediction function so you can inspect the segmentation masks:
python predict_h3.py runs/20261110-002838 --first 4

Results
A UNET with a SWAHE layer instead of MAX Pooling does not segment significantly different than a UNET with MAx Pooling.   However, masks produced by the UNET with the SWAHE had much smoother boundaries indicating SWAHE may have helped the network identify the edges of structures better in blurry or low contrast conditions.  

I learned that pooling has less of an effect on the UNET segmentation outcome than I thought it did and AHE may be useful in smoothing the boundaries of segmented mask, more modification to the architecture would need to be done to produce significantly different segmentation results.   
