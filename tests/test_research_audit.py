import json
import numpy as np
import pytest
import tensorflow as tf
from src.models.research_hybrid_model import ResearchHybridMusicModel, MusicGenerationLoss
from audit.run_experiment import split_pieces, synthetic_pieces, markov_baselines, VARIANTS
from src.preprocessing.midi_processor import MidiProcessor

def model(**kwargs):
    return ResearchHybridMusicModel(128,d_model=16,num_heads=4,num_layers=2,lstm_units=16,max_length=8,
                                    dropout_rate=0,num_styles=0,**kwargs)

@pytest.mark.parametrize("variant",list(VARIANTS))
def test_causal_prefix_and_gradients(variant):
    tf.keras.utils.set_random_seed(23)
    m=model(**VARIANTS[variant])
    a=tf.constant([[0,60,61,62,63,64]])
    b=tf.constant([[0,60,61,100,101,102]])
    np.testing.assert_allclose(m(a)[:,:3],m(b)[:,:3],atol=1e-6)
    with tf.GradientTape() as tape:
        logits=m(a,training=True)
        loss=tf.reduce_mean(MusicGenerationLoss()(a,logits))
    grads=tape.gradient(loss,m.trainable_variables)
    assert all(g is not None and bool(tf.reduce_all(tf.math.is_finite(g))) for g in grads)
    assert any(float(tf.reduce_sum(tf.abs(g)))>0 for g in grads)

def test_save_reload(tmp_path):
    m=model()
    x=tf.constant([[0,60,61,62]])
    expected=m(x).numpy()
    p=tmp_path/"hybrid.keras";m.save(p)
    restored=tf.keras.models.load_model(p)
    np.testing.assert_allclose(expected,restored(x),atol=1e-6)
    assert restored.max_length==8 and restored.dropout_rate==0

def test_sampling_seed_and_context():
    m=model()
    a=m.generate_music([[60,61]],length=10,top_k=999,seed=5)
    b=m.generate_music([[60,61]],length=10,top_k=999,seed=5)
    assert a.shape==(1,12)
    np.testing.assert_array_equal(a,b)

def test_nucleus_inverse_permutation():
    class Fixed(ResearchHybridMusicModel):
        def call(self,inputs,**kwargs):
            # token 2 strongest, token 0 far weaker; top_p=.1 must retain only 2.
            shape=tf.shape(inputs)
            return tf.broadcast_to(tf.constant([1.,0.,10.,2.]),[shape[0],shape[1],4])
    m=Fixed(4,d_model=8,num_heads=2,num_layers=2,lstm_units=8,num_styles=0,max_length=8)
    out=m.generate_music([[1]],length=5,top_k=0,top_p=.1,seed=1)
    np.testing.assert_array_equal(out.numpy(),[[1,2,2,2,2,2]])

def test_piece_split_and_fixture_rejection():
    pieces=synthetic_pieces()
    arrays,groups=split_pieces(pieces,24)
    assert [len(x) for x in arrays]==[42,9,9]
    assert not(set(groups[0])&set(groups[1]) or set(groups[0])&set(groups[2]) or set(groups[1])&set(groups[2]))
    assert all(len(x)==9 for x in markov_baselines(arrays[0],arrays[2]).values())
    with pytest.raises(ValueError): split_pieces([{"group":str(i),"notes":[0,1,2,3]} for i in range(3)],24)
    with pytest.raises(ValueError): split_pieces(pieces+[{"group":"duplicate","notes":pieces[0]["notes"]}],24)

def test_midi_grid_accepts_start_end():
    processor=MidiProcessor()
    assert processor.notes_to_sequence([{"pitch":60,"start":0,"end":.5}],time_step=.25)==["60","60"]

def test_descriptive_pitch_metrics():
    from src.utils.research_evaluation import AdvancedMusicMetrics, ModelComparison
    m=AdvancedMusicMetrics()
    seq=[np.array([0,2,5,25])]
    assert m.analyze_interval_patterns(seq)["step_ratio"]==pytest.approx(1/3)
    assert m.analyze_interval_patterns(seq)["skip_ratio"]==pytest.approx(1/3)
    assert m.analyze_interval_patterns(seq)["leap_ratio"]==pytest.approx(1/3)
    assert m.analyze_harmonic_progressions(seq)=={}
    assert m.analyze_rhythm_patterns(seq)=={}
    assert "overall_theory_score" not in m.calculate_music_theory_score(seq)
    assert "ks_p_value" not in ModelComparison()._calculate_similarity_metrics(seq,seq)
