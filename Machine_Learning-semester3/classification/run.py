import os.path
import sys

from implementations_custom import *
from feature_processing import *
from proj1_helpers import *

test_data_path = os.path.join("data", "test.csv")
train_data_path = os.path.join("data", "train.csv")

if os.path.exists(test_data_path) and os.path.exists(train_data_path):
    print('Loading training data...')
    y, tX, ids_tr = load_csv_data('data/train.csv')

else:
    print('The train and test data files need to be in the data/ directory.')
    sys.exit()


# Feature processing
threshold = 0.5
del_index, tX, percentage = invalid_data_process(tX, threshold)

# Optimal hyper-parameters
degree = 6
gamma = 0.1

# Train model
tX = build_poly(tX,degree)

XTrain, mean, std = standardize_tr(tX)
XTrain = add_ones(XTrain)

initial_w = np.ones(XTrain.shape[1])
max_iters = 1000

losses_LSGD, w = least_squares_GD_custom(y, XTrain, initial_w, max_iters, gamma)
tr_accuracy = eval_accuracy(y, XTrain, w)

print(f"Computed model prediction accuracy: {tr_accuracy}")

# Load the test data
YTest, XTest, ids = load_csv_data('data/test.csv')

# Prepare test data
tX_test = np.delete(XTest, del_index, axis=1)
tX_test = build_poly(tX_test, degree)
tX_test = standardize_te(tX_test, mean, std)
tX_test = add_ones(tX_test)

# Generate predictions for the test data
weights = w
y_pred = predict_labels(weights, tX_test)
y_pred[y_pred == 0] = -1

# Create the csv submission
create_csv_submission(ids, y_pred, 'predictions.csv')

print('You can now find the predictions in "predictions.csv"')
