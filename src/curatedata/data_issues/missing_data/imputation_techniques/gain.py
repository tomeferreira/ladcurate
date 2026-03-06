# Necessary packages
import tensorflow.compat.v1 as tf
import numpy as np

class GAIN:

    def normalization(self, data, parameters=None):
        '''Normalize data in [0, 1] range.

    Args:
      - data: original data

    Returns:
      - norm_data: normalized data
      - norm_parameters: min_val, max_val for each feature for renormalization
    '''

        # Parameters
        _, dim = data.shape
        norm_data = data.copy()

        if parameters is None:

            # MixMax normalization
            min_val = np.zeros(dim)
            max_val = np.zeros(dim)

            # For each dimension
            for i in range(dim):
                min_val[i] = np.nanmin(norm_data[:, i])
                norm_data[:, i] = norm_data[:, i] - np.nanmin(norm_data[:, i])
                max_val[i] = np.nanmax(norm_data[:, i])
                norm_data[:, i] = norm_data[:, i] / (np.nanmax(norm_data[:, i]) + 1e-6)

                # Return norm_parameters for renormalization
            norm_parameters = {'min_val': min_val,
                               'max_val': max_val}

        else:
            min_val = parameters['min_val']
            max_val = parameters['max_val']

            # For each dimension
            for i in range(dim):
                norm_data[:, i] = norm_data[:, i] - min_val[i]
                norm_data[:, i] = norm_data[:, i] / (max_val[i] + 1e-6)

            norm_parameters = parameters

        return norm_data, norm_parameters

    def renormalization(self, norm_data, norm_parameters):
        '''Renormalize data from [0, 1] range to the original range.

    Args:
      - norm_data: normalized data
      - norm_parameters: min_val, max_val for each feature for renormalization

    Returns:
      - renorm_data: renormalized original data
    '''

        min_val = norm_parameters['min_val']
        max_val = norm_parameters['max_val']

        _, dim = norm_data.shape
        renorm_data = norm_data.copy()

        for i in range(dim):
            renorm_data[:, i] = renorm_data[:, i] * (max_val[i] + 1e-6)
            renorm_data[:, i] = renorm_data[:, i] + min_val[i]

        return renorm_data

    def rounding(self, imputed_data, data_x):
        '''Round imputed data for categorical variables.

    Args:
      - imputed_data: imputed data
      - data_x: original data with missing values

    Returns:
      - rounded_data: rounded imputed data
    '''

        _, dim = data_x.shape
        rounded_data = imputed_data.copy()

        for i in range(dim):
            temp = data_x[~np.isnan(data_x[:, i]), i]
            # Only for the categorical variable
            if len(np.unique(temp)) < 20:
                rounded_data[:, i] = np.round(rounded_data[:, i])

        return rounded_data

    def xavier_init(self, size):
        '''Xavier initialization.

    Args:
      - size: vector size

    Returns:
      - initialized random vector.
    '''
        in_dim = size[0]
        xavier_stddev = 1. / tf.sqrt(in_dim / 2.)
        return tf.random_normal(shape=size, stddev=xavier_stddev)

    def binary_sampler(self, p, rows, cols):
        '''Sample binary random variables.

    Args:
      - p: probability of 1
      - rows: the number of rows
      - cols: the number of columns

    Returns:
      - binary_random_matrix: generated binary random matrix.
    '''
        unif_random_matrix = np.random.uniform(0., 1., size=[rows, cols])
        binary_random_matrix = 1 * (unif_random_matrix < p)
        return binary_random_matrix

    def uniform_sampler(self, low, high, rows, cols):
        '''Sample uniform random variables.

    Args:
      - low: low limit
      - high: high limit
      - rows: the number of rows
      - cols: the number of columns

    Returns:
      - uniform_random_matrix: generated uniform random matrix.
    '''
        return np.random.uniform(low, high, size=[rows, cols])

    def sample_batch_index(self, total, batch_size):
        '''Sample index of the mini-batch.

    Args:
      - total: total number of samples
      - batch_size: batch size

    Returns:
      - batch_idx: batch index
    '''
        total_idx = np.random.permutation(total)
        batch_idx = total_idx[:batch_size]
        return batch_idx

    def __init__(self):
        self.G_sample = None
        self.X = None
        self.M = None
        self.sess = None

    def train(self, data_train, gain_parameters):
        tf.disable_v2_behavior()

        # Define mask matrix
        data_m_train = 1 - np.isnan(data_train)

        # System parameters
        batch_size = gain_parameters['batch_size']
        hint_rate = gain_parameters['hint_rate']
        alpha = gain_parameters['alpha']
        iterations = gain_parameters['iterations']

        # Other parameters
        no_train, dim = data_train.shape

        # Hidden state dimensions
        h_dim = int(dim)

        # Normalization
        norm_data_train, norm_parameters_train = self.normalization(data_train)
        norm_data_train_x = np.nan_to_num(norm_data_train, nan=0)

        ## GAIN architecture
        # Input placeholders
        # Data vector
        self.X = tf.placeholder(tf.float32, shape=[None, dim])
        # Mask vector
        self.M = tf.placeholder(tf.float32, shape=[None, dim])
        # Hint vector
        H = tf.placeholder(tf.float32, shape=[None, dim])

        # Discriminator variables
        D_W1 = tf.Variable(self.xavier_init([dim * 2, h_dim]))  # Data + Hint as inputs
        D_b1 = tf.Variable(tf.zeros(shape=[h_dim]))

        D_W2 = tf.Variable(self.xavier_init([h_dim, h_dim]))
        D_b2 = tf.Variable(tf.zeros(shape=[h_dim]))

        D_W3 = tf.Variable(self.xavier_init([h_dim, dim]))
        D_b3 = tf.Variable(tf.zeros(shape=[dim]))  # Multi-variate outputs

        theta_D = [D_W1, D_W2, D_W3, D_b1, D_b2, D_b3]

        # Generator variables
        # Data + Mask as inputs (Random noise is in missing components)
        G_W1 = tf.Variable(self.xavier_init([dim * 2, h_dim]))
        G_b1 = tf.Variable(tf.zeros(shape=[h_dim]))

        G_W2 = tf.Variable(self.xavier_init([h_dim, h_dim]))
        G_b2 = tf.Variable(tf.zeros(shape=[h_dim]))

        G_W3 = tf.Variable(self.xavier_init([h_dim, dim]))
        G_b3 = tf.Variable(tf.zeros(shape=[dim]))

        theta_G = [G_W1, G_W2, G_W3, G_b1, G_b2, G_b3]

        ## GAIN functions
        # Generator
        def generator(x, m):
            # Concatenate Mask and Data
            inputs = tf.concat(values=[x, m], axis=1)
            G_h1 = tf.nn.relu(tf.matmul(inputs, G_W1) + G_b1)
            G_h2 = tf.nn.relu(tf.matmul(G_h1, G_W2) + G_b2)
            # MinMax normalized output
            G_prob = tf.nn.sigmoid(tf.matmul(G_h2, G_W3) + G_b3)
            return G_prob

        # Discriminator
        def discriminator(x, h):
            # Concatenate Data and Hint
            inputs = tf.concat(values=[x, h], axis=1)
            D_h1 = tf.nn.relu(tf.matmul(inputs, D_W1) + D_b1)
            D_h2 = tf.nn.relu(tf.matmul(D_h1, D_W2) + D_b2)
            D_logit = tf.matmul(D_h2, D_W3) + D_b3
            D_prob = tf.nn.sigmoid(D_logit)
            return D_prob

        ## GAIN structure
        # Generator
        self.G_sample = generator(self.X, self.M)

        # Combine with observed data
        Hat_X = self.X * self.M + self.G_sample * (1 - self.M)

        # Discriminator
        D_prob = discriminator(Hat_X, H)

        ## GAIN loss
        D_loss_temp = -tf.reduce_mean(self.M * tf.log(D_prob + 1e-8) \
                                      + (1 - self.M) * tf.log(1. - D_prob + 1e-8))

        G_loss_temp = -tf.reduce_mean((1 - self.M) * tf.log(D_prob + 1e-8))

        MSE_loss = \
            tf.reduce_mean((self.M * self.X - self.M * self.G_sample) ** 2) / tf.reduce_mean(self.M)

        D_loss = D_loss_temp
        G_loss = G_loss_temp + alpha * MSE_loss

        ## GAIN solver
        D_solver = tf.train.AdamOptimizer().minimize(D_loss, var_list=theta_D)
        G_solver = tf.train.AdamOptimizer().minimize(G_loss, var_list=theta_G)

        ## Iterations
        sess = tf.Session()
        self.sess = sess
        sess.run(tf.global_variables_initializer())

        # Start Iterations
        for it in range(iterations):
            # Sample batch
            batch_idx = self.sample_batch_index(no_train, batch_size)
            X_mb = norm_data_train_x[batch_idx, :]
            M_mb = data_m_train[batch_idx, :]
            # Sample random vectors
            Z_mb = self.uniform_sampler(0, 0.01, batch_idx.shape[0], dim)
            # Sample hint vectors
            H_mb_temp = self.binary_sampler(hint_rate, batch_idx.shape[0], dim)
            H_mb = M_mb * H_mb_temp

            # Combine random vectors with observed vectors
            X_mb = M_mb * X_mb + (1 - M_mb) * Z_mb

            _, D_loss_curr = sess.run([D_solver, D_loss_temp],
                                      feed_dict={self.M: M_mb, self.X: X_mb, H: H_mb})
            _, G_loss_curr, MSE_loss_curr = \
                sess.run([G_solver, G_loss_temp, MSE_loss],
                         feed_dict={self.X: X_mb, self.M: M_mb, H: H_mb})
            
            if it % 50 == 0:  # Print every 100 iterations
                print(f"Iter {it:5d} | D_loss: {D_loss_curr:.4f} | G_loss: {G_loss_curr:.4f}")
                
                # Check for NaN - this is collapse
                if np.isnan(D_loss_curr) or np.isnan(G_loss_curr):
                    print("WARNING: NaN detected - model has collapsed!")
                    break
                    
                # Check for degenerate values
                if D_loss_curr < 1e-6:
                    print("WARNING: Discriminator loss near zero - possible collapse!")
                if G_loss_curr > 1e4:
                    print("WARNING: Generator loss exploding!")

    def predict(self, data_test):
        data_m_test = 1 - np.isnan(data_test)
        no_test, dim = data_test.shape

        norm_data_test, norm_parameters_test = self.normalization(data_test)
        norm_data_test_x = np.nan_to_num(norm_data_test, nan=0)

        ## Return imputed data
        Z_mb = self.uniform_sampler(0, 0.01, no_test, dim)
        M_mb = data_m_test
        X_mb = norm_data_test_x
        X_mb = M_mb * X_mb + (1 - M_mb) * Z_mb

        imputed_data = self.sess.run([self.G_sample], feed_dict={self.X: X_mb, self.M: M_mb})[0]

        imputed_data = data_m_test * norm_data_test_x + (1 - data_m_test) * imputed_data

        # Renormalization
        imputed_data = self.renormalization(imputed_data, norm_parameters_test)

        # Rounding
        # imputed_data = self.rounding(imputed_data, data_test)

        return imputed_data
