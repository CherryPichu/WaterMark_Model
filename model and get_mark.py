
class HostPreProcess(keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.preprocess = layers.Conv2D(16, 3, strides=1, padding='same')
    def call(self, x, training=False):
        return self.preprocess(x)

class WMPreProcess(keras.layers.Layer):
    def __init__(self, img_hw=(240,320), **kwargs):
        super().__init__(**kwargs)
        self.target_h, self.target_w = img_hw

        self.ct1   = layers.Conv2DTranspose(16, 3, strides=(2,2), padding='valid', use_bias=False)
        self.bn1   = layers.BatchNormalization(); self.act1 = layers.ReLU()
        self.pool1 = layers.AveragePooling2D(pool_size=2, strides=1)

        self.ct2   = layers.Conv2DTranspose(16, 3, strides=(3,2), padding='valid', output_padding=(2,1), use_bias=False)
        self.bn2   = layers.BatchNormalization(); self.act2 = layers.ReLU()
        self.pool2 = layers.AveragePooling2D(pool_size=2, strides=1)

        self.ct3   = layers.Conv2DTranspose(16, 3, strides=(1,2), padding='same', use_bias=False)
        self.bn3   = layers.BatchNormalization(); self.act3 = layers.ReLU()
        self.pool3 = layers.AveragePooling2D(pool_size=2, strides=1)

        self.ct4   = layers.Conv2DTranspose(1, 3, strides=(5,5), padding='valid', output_padding=3, use_bias=True)
        self.pool4 = layers.AveragePooling2D(pool_size=2, strides=1)
    def call(self, mark, training=False):
        x = self.ct1(mark); x = self.bn1(x, training=training); x = self.act1(x); x = self.pool1(x)
        x = self.ct2(x);   x = self.bn2(x, training=training); x = self.act2(x); x = self.pool2(x)
        x = self.ct3(x);   x = self.bn3(x, training=training); x = self.act3(x); x = self.pool3(x)
        x = self.ct4(x);   x = self.pool4(x)
        
        x = x[:, :self.target_h, :self.target_w, :]
        return x

class EmbeddingNetwork(keras.Model):
    def __init__(self, strength=1.0, **kwargs):
        super().__init__(**kwargs)
        self.strength = tf.Variable(float(strength), trainable=False, dtype=tf.float32, name='strength')
        self.conv1 = layers.Conv2D(16, 3, padding='same')
        self.bn1   = layers.BatchNormalization()
        self.act1  = layers.ReLU()
        self.conv2 = layers.Conv2D(16, 3, padding='same')
        self.bn2   = layers.BatchNormalization()
        self.act2  = layers.ReLU()
        self.conv3 = layers.Conv2D(16, 3, padding='same')
        self.bn3   = layers.BatchNormalization()
        self.act3  = layers.ReLU()
        self.outc  = layers.Conv2D(3, 3, padding='same', activation='tanh')
    def call(self, img_feat, mark_feat, training=False):
        x = tf.concat([mark_feat * self.strength, img_feat], axis=-1)  # channels_last
        x = self.conv1(x); x = self.bn1(x, training=training); x = self.act1(x)
        x = self.conv2(x); x = self.bn2(x, training=training); x = self.act2(x)
        x = self.conv3(x); x = self.bn3(x, training=training); x = self.act3(x)
        y = self.outc(x)
        return y

class Watermarking(keras.Model):
    def __init__(self, strength=1.0, img_shape=(240,320,3), mark_shape=(8,8,1), **kwargs):
        super().__init__(**kwargs)
        self.host_pre_process = HostPreProcess(name='HostPreProcess')
        self.wm_pre_process   = WMPreProcess(img_hw=img_shape[:2], name='WMPreProcess')
        self.embedding        = EmbeddingNetwork(strength=strength, name='EmbeddingNetwork')
        self._img_shape = img_shape
        self._mark_shape = mark_shape
    def call(self, inputs, training=False):
        img, mark = inputs  # img: (B,H,W,3), mark: (B,8,8,1)
        img_processed  = self.host_pre_process(img, training=training)
        mark_processed = self.wm_pre_process(mark, training=training)
        y = self.embedding(img_processed, mark_processed, training=training)
        return y  # (B,H,W,3), tanh

class WatermarkExtactor(keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = layers.Conv2D(128, 2, strides=5, padding='valid')
        self.bn1   = layers.BatchNormalization(); self.act1 = layers.ReLU()
        self.conv2 = layers.Conv2D(64,  2, strides=(1,2), padding='valid')
        self.bn2   = layers.BatchNormalization(); self.act2 = layers.ReLU()
        self.conv3 = layers.Conv2D(32,  2, strides=(3,2), padding='valid')
        self.bn3   = layers.BatchNormalization(); self.act3 = layers.ReLU()
        self.outc  = layers.Conv2D(1,   2, strides=2, padding='valid', activation='tanh')
    def call(self, x, training=False):
        x = self.conv1(x); x = self.bn1(x, training=training); x = self.act1(x)
        x = self.conv2(x); x = self.bn2(x, training=training); x = self.act2(x)
        x = self.conv3(x); x = self.bn3(x, training=training); x = self.act3(x)
        y = self.outc(x) 
        return y


def generate_mark(size:int=8) -> np.array:
    # (np.random.randint(2) - 0.5)*2  => {-1, +1}
    return (np.random.randint(2, size=(size, size)) - 0.5) * 2.0


def get_mark_batch(n_batch:int, size:int=8, same_mark:bool=True) -> np.ndarray:
    if same_mark:
        mark = generate_mark(size=size)
        marks = np.repeat(mark[None, ...], n_batch, axis=0)  # (B, H, W)
    else:
        marks = np.array([generate_mark(size=size) for _ in range(n_batch)])
    # Keras는 NHWC를 사용하므로 마지막 채널 축 추가
    return marks[..., None].astype(np.float32)  # (B, H, W, 1)
