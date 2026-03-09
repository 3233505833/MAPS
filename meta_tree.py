from tensorflow import keras
from tensorflow.keras import layers
import tensorflow as tf
import tensorflow.keras as keras
import random
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_absolute_error
import csv
import json
import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score, cohen_kappa_score,
    mean_absolute_error, mean_squared_error, r2_score
)
import numpy as np
from sklearn.metrics import accuracy_score
from Tree_Model import Tree_Node
from Tree_Model import Tree_Leaf
from tensorflow.python.platform import flags
import convert_to_tensor
FLAGS = flags.FLAGS
flags.DEFINE_string('train_file', 'XXX.npy', 'file for training.')
flags.DEFINE_string('test_file', 'XXX.npy', 'file for testing.')
flags.DEFINE_string('train_test_split_seed', 'seed', '42')
Depth=10
def compute_metrics(y_true, y_pred):
    y_pred_classes = tf.argmax(y_pred, axis=1)
    accuracy = accuracy_score(y_true, y_pred_classes)
    precision = precision_score(y_true, y_pred_classes, average='macro')
    recall = recall_score(y_true, y_pred_classes, average='macro')
    f1 = f1_score(y_true, y_pred_classes, average='macro')
    mae = mean_absolute_error(y_true, y_pred_classes)
    return accuracy, precision, recall, f1, mae

def creat_model(depth):
    inputs = layers.Input(
        name="my_input_layer", shape=(674), dtype=tf.float32
    )  
    batch_size = tf.shape(inputs)[0]  
    mid_outputs = Tree_Node(depth)(inputs)
    outputs = Tree_Leaf(depth)(mid_outputs, batch_size)
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

def compute_loss(model, x, y):
    logits = model(x)
    get_cross_loss =tf.keras.losses.SparseCategoricalCrossentropy()
    cross_loss=get_cross_loss(y,logits)
    return cross_loss, logits
def copy_model(model, x):
    copied_model = creat_model(Depth)
    copied_model(tf.convert_to_tensor(x))
    copied_model.set_weights(model.get_weights())
    return copied_model

def np_to_tensor(list_of_numpy_objs):
    return (tf.convert_to_tensor(obj) for obj in list_of_numpy_objs)

def compute_gradients(model, x, y):
    with tf.GradientTape() as tape:
        loss, _ = compute_loss(model, x, y)
    return tape.gradient(loss, model.trainable_variables), loss

def apply_gradients(optimizer, gradients, variables):
    optimizer.apply_gradients(zip(gradients, variables))

def train_batch(support_x, support_y, model, optimizer):
    tensor_x, tensor_y = np_to_tensor((support_x, support_y))
    gradients, loss = compute_gradients(model, tensor_x, tensor_y)
    apply_gradients(optimizer, gradients, model.trainable_variables)
    return loss


def train_maml(model, train_file, epochs, train_npy, C1_optimizer, lr, C3, C4_optimizer, C5_lr, depth):
    np.random.seed(42)
    np.random.shuffle(train_npy)
    val_npy = train_npy[:50]
    train_npy = train_npy[50:]
    best_val_loss = float('inf')
    batch_size = 1000  
    for i_epochs in range(epochs):
        epoch_loss = 0.0
        all_train_preds = []
        all_train_labels = []
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
        total_test_loss = 0  
        for i in range(0, len(train_npy), batch_size):
            batch_tasks = random.sample(list(train_npy), batch_size)
            for t in batch_tasks:
                support_task, query_task = t
                support_x = support_task[:, :-3].astype(float)
                support_y = support_task[:, -3].astype(int)
                query_x = query_task[:, :-3].astype(float)
                query_y = query_task[:, -3].astype(int)
                with tf.GradientTape() as test_tape:
                    with tf.GradientTape() as train_tape:
                        train_loss, _ = compute_loss(model, support_x, support_y)
                    gradients = train_tape.gradient(train_loss, model.trainable_variables)
                    model_copy = copy_model(model, support_x) 
                    model_copy.layers[2].decision_fn.kernel = tf.subtract(model.layers[2].decision_fn.kernel,
                                                                          tf.multiply(C3, gradients[0]))
                    model_copy.layers[2].decision_fn.bias = tf.subtract(model.layers[2].decision_fn.bias,
                                                                        tf.multiply(C3, gradients[1]))
                    model_copy.layers[4].pi = tf.subtract(model.layers[4].pi, tf.multiply(C3, gradients[2]))
                    test_loss, query_predictions = compute_loss(model_copy, query_x, query_y)
                    test_loss = tf.reduce_mean(test_loss)  
                    total_test_loss += test_loss
                    all_train_preds.append(query_predictions)
                    all_train_labels.append(query_y)
                gradients = test_tape.gradient(total_test_loss, model.trainable_variables)
                optimizer.apply_gradients(zip(gradients, model.trainable_variables))  

            epoch_loss += train_loss.numpy()
            del model_copy  
            if i % 1000 == 0:
                all_val_preds = []
                all_val_labels = []
                val_loss_total = 0.0

                for j, t in enumerate(val_npy):
                    val_support_task, val_query_task = t
                    val_support_x = tf.convert_to_tensor(val_support_task[:, :-3].astype(float))
                    val_support_y = tf.convert_to_tensor(val_support_task[:, -3].astype(int))
                    val_query_x = tf.convert_to_tensor(val_query_task[:, :-3].astype(float))
                    val_query_y = tf.convert_to_tensor(val_query_task[:, -3].astype(int))

                    copied_model = copy_model(model, val_support_x)  
                    optimizer = keras.optimizers.Adam(learning_rate=C5_lr)  
                    train_batch(val_support_x, val_support_y, copied_model, optimizer)
                    val_loss, val_query_predictions = compute_loss(copied_model, val_query_x, val_query_y)

                    all_val_preds.append(val_query_predictions)
                    all_val_labels.append(val_query_y)

                    val_loss_total += val_loss.numpy()
                    del copied_model
                all_val_preds = tf.concat(all_val_preds, axis=0)
                all_val_labels = tf.concat(all_val_labels, axis=0)
                y_pred_classes = tf.argmax(all_val_preds, axis=1)

                precision_weighted = precision_score(all_val_labels, y_pred_classes, average='weighted')
                recall_weighted = recall_score(all_val_labels, y_pred_classes, average='weighted')
                f1_weighted = f1_score(all_val_labels, y_pred_classes, average='weighted')

                precision_micro = precision_score(all_val_labels, y_pred_classes, average='micro')
                recall_micro = recall_score(all_val_labels, y_pred_classes, average='micro')
                f1_micro = f1_score(all_val_labels, y_pred_classes, average='micro')

                precision_macro = precision_score(all_val_labels, y_pred_classes, average='macro')
                recall_macro = recall_score(all_val_labels, y_pred_classes, average='macro')
                f1_macro = f1_score(all_val_labels, y_pred_classes, average='macro')

                accuracy = accuracy_score(all_val_labels, y_pred_classes)
                cohen_kappa = cohen_kappa_score(all_val_labels, y_pred_classes)

                mean_squared_error_value = mean_squared_error(all_val_labels, y_pred_classes)
                root_mean_squared_error = np.sqrt(mean_squared_error_value)
                mean_absolute_error_value = mean_absolute_error(all_val_labels, y_pred_classes)
                r2_score_value = r2_score(all_val_labels, y_pred_classes)

                pearson_corr = np.corrcoef(all_val_labels, y_pred_classes)[0, 1]  
                spearman_corr = np.corrcoef(all_val_labels, y_pred_classes)[0, 1]  
        all_train_preds = tf.concat(all_train_preds, axis=0).numpy()
        all_train_labels = tf.concat(all_train_labels, axis=0).numpy()

        train_accuracy, train_precision, train_recall, train_f1, train_mae = compute_metrics(all_train_labels, all_train_preds)
    wandb.finish()
train_meta_data = np.load(FLAGS.train_file,allow_pickle=True)
model=creat_model(Depth)

import os
import yaml
import time

exp_config_dict = {f"C{i}": None for i in range(1, 7)}
expdir="exp"+str(time.strftime("%Y-%m-%d-%H_%M_%S", time.localtime(int(float(int(time.time()))))))
os.mkdir(expdir)
with open(os.path.join(expdir, "exp_config.yaml"), "w", encoding="utf-8") as f:
    yaml.dump(exp_config_dict, f)
train_maml(model,FLAGS.train_file, C6,train_meta_data, C1, C2, C3, C4, C5, depth=Depth)
