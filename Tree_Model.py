import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
class Tree_Node(keras.Model):
    def __init__(self, depth):
        super().__init__()
        self.depth = depth
        self.num_leaves = 2 ** depth
        self.num_classes = 4
        self.decision_fn = layers.Dense(
            kernel_initializer=keras.initializers.RandomNormal(),bias_initializer=keras.initializers.RandomNormal(),units=self.num_leaves,use_bias=True, activation="sigmoid", name="decision"
        )
    def call(self, features):
        mid_tree_output=self.decision_fn(features)
        return mid_tree_output
class Tree_Leaf(keras.Model):
    def __init__(self, depth):
        super().__init__()
        self.depth = depth
        self.num_leaves = 2 ** depth
        self.num_classes = 4
        self.pi = tf.Variable(
            initial_value=tf.random_normal_initializer()(
                shape=[self.num_leaves, self.num_classes]
            ),
            dtype="float32",
            trainable=True,
        )
    def call(self, mid_tree,batch_size):#
        decisions = tf.expand_dims(
           mid_tree, axis=2
        )  
        decisions = layers.concatenate(
            [decisions, 1 - decisions], axis=2
        ) 
        mu = tf.ones([batch_size, 1, 1])

        begin_idx = 1
        end_idx = 2
        
        for level in range(self.depth):
            mu = tf.reshape(mu, [batch_size, -1, 1]) 
            mu = tf.tile(mu, (1, 1, 2))  
            level_decisions = decisions[
                :, begin_idx:end_idx, :
            ]  
            mu = mu * level_decisions 
            begin_idx = end_idx
            end_idx = begin_idx + 2 ** (level + 1)

        mu = tf.reshape(mu, [batch_size, self.num_leaves])  
        probabilities = keras.activations.softmax(self.pi)  
        outputs = tf.matmul(mu, probabilities) 
        return outputs
