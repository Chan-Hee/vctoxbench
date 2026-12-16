from pathlib import Path
import os, json

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow.compat.v1 as tf
import numpy as np

tf.disable_eager_execution()
R = Path(__file__).resolve().parents[2]
A = R / "models/additional_20261201/PerturbNet/assets"
P = A / "models/lincs/PerturbNet/holdout1/cellvae/150ep/model/model-151"
O = R / "outputs/additional_models_20261201/PerturbNet"
reader = tf.train.load_checkpoint(str(P))
weights = {k: reader.get_tensor(k) for k in reader.get_variable_to_shape_map()}
np.savez_compressed(O / "official_tf_weights.npz", **weights)
print({k: v.shape for k, v in weights.items()})
with tf.Graph().as_default() as g:
    saver = tf.train.import_meta_graph(str(P) + ".meta", clear_devices=True)
    print(
        [
            (op.name, [str(o.shape) for o in op.outputs])
            for op in g.get_operations()
            if op.name.startswith(("encoder/dense", "decoder/dense", "data", "training_flag"))
        ][:100]
    )
    data = np.load(O / "gene_order_matching.npz")["paired_native"][:8]
    with tf.Session(config=tf.ConfigProto(device_count={"GPU": 0})) as sess:
        saver.restore(sess, str(P))
        mu = sess.run(
            g.get_tensor_by_name("encoder/dense_2/BiasAdd:0"),
            {g.get_tensor_by_name("data:0"): data, g.get_tensor_by_name("training_flag:0"): False},
        )
        # Feed the decoder first MatMul input to deterministic known latent probes.
        dec_in = g.get_operation_by_name("decoder/dense/MatMul").inputs[0]
        dec = sess.run(
            g.get_tensor_by_name("decoder/dense_2/BiasAdd:0"),
            {dec_in: mu, g.get_tensor_by_name("training_flag:0"): False},
        )
        scale = sess.run(
            g.get_tensor_by_name("encoder/Softplus:0"),
            {g.get_tensor_by_name("data:0"): data, g.get_tensor_by_name("training_flag:0"): False},
        )
    np.savez_compressed(
        O / "official_tf_equivalence_fixture.npz", x=data, mu=mu, scale=scale, decoder_mu=dec
    )
    print("Exported reference fixture")
