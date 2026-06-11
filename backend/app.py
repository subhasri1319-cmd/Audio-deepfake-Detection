

import os, json, hashlib, tempfile, uuid, traceback
from datetime import datetime, timedelta
from functools import wraps

import numpy as np
import librosa
import bcrypt

from flask import Flask, request, jsonify, session
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address


MODEL_PATH   = os.path.join(os.path.dirname(__file__), 'model', 'lstm_model.h5')
USERS_PATH   = os.path.join(os.path.dirname(__file__), 'users.json')
SECRET_KEY   = os.environ.get('AUDIOGUARD_SECRET', 'audioguard-dev-secret-change-in-prod')
SESSION_MINS = 15
MAX_HISTORY  = 50
LOCKOUT_ATTEMPTS = 5
LOCKOUT_MINS     = 10


SAMPLE_RATE = 22050
DURATION    = 3.0
N_MFCC      = 40
MAX_LEN     = 100


app = Flask(__name__)
app.secret_key = SECRET_KEY
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    PERMANENT_SESSION_LIFETIME=timedelta(minutes=SESSION_MINS),
)

CORS(app, supports_credentials=True, origins=['http://127.0.0.1:5500', 'http://localhost:5500'])

limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=[],
    storage_uri='memory://',
)


try:
    import tensorflow as tf

    
    class _CompatDense(tf.keras.layers.Dense):
        def __init__(self, *args, **kwargs):
            kwargs.pop('quantization_config', None)
            super().__init__(*args, **kwargs)

    class _CompatLSTM(tf.keras.layers.LSTM):
        def __init__(self, *args, **kwargs):
            kwargs.pop('quantization_config', None)
            super().__init__(*args, **kwargs)

    class _CompatDropout(tf.keras.layers.Dropout):
        def __init__(self, *args, **kwargs):
            kwargs.pop('quantization_config', None)
            super().__init__(*args, **kwargs)

    _custom_objects = {
        'Dense':   _CompatDense,
        'LSTM':    _CompatLSTM,
        'Dropout': _CompatDropout,
    }

    with tf.keras.utils.custom_object_scope(_custom_objects):
        model = tf.keras.models.load_model(MODEL_PATH)

    print(f'[INFO] Keras LSTM model loaded from {MODEL_PATH}')
    model.summary()

except Exception as e:
    model = None
    print(f'[WARN] Could not load model: {e}')


def load_users():
    if not os.path.exists(USERS_PATH):
        return {}
    with open(USERS_PATH, 'r') as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return {}

def save_users(users):
    with open(USERS_PATH, 'w') as f:
        json.dump(users, f, indent=2)

def hash_username(username: str) -> str:
    return hashlib.sha256(username.strip().lower().encode()).hexdigest()

def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt()).decode()

def check_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode(), hashed.encode())

def validate_username(u: str):
    import re
    if not u or len(u) < 3 or len(u) > 20:
        return 'Username must be 3–20 characters.'
    if not re.match(r'^[a-zA-Z0-9_]+$', u):
        return 'Username may only contain letters, numbers, and underscores.'
    return None

def validate_password(p: str):
    if not p or len(p) < 8:
        return 'Password must be at least 8 characters.'
    if not any(c.isupper() for c in p):
        return 'Password must contain an uppercase letter.'
    if not any(c.islower() for c in p):
        return 'Password must contain a lowercase letter.'
    if not any(c.isdigit() for c in p):
        return 'Password must contain a digit.'
    if not any(c in set('!@#$%^&*(),.?":{}|<>_-') for c in p):
        return 'Password must contain a special character.'
    return None


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_hash' not in session:
            return jsonify({'error': 'Not authenticated.'}), 401
        return f(*args, **kwargs)
    return decorated


def extract_features(path: str):
    """Returns ndarray of shape (100, 40) or None on failure."""
    try:
        audio, sr = librosa.load(path, sr=SAMPLE_RATE, duration=DURATION)
        if len(audio) == 0:
            return None
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        if mfcc.shape[1] < MAX_LEN:
            pad_width = MAX_LEN - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode='constant')
        else:
            mfcc = mfcc[:, :MAX_LEN]
        return mfcc.T  # shape (100, 40)
    except Exception as e:
        print(f'[ERROR] Feature extraction failed: {e}')
        return None

def compute_breakdown(path: str) -> dict:
    """Breakdown metrics using full audio (no duration cap for analysis)."""
    try:
        y, sr    = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        mfcc     = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        chroma   = librosa.feature.chroma_stft(y=y, sr=sr)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

        norms = np.linalg.norm(mfcc, axis=0) + 1e-9
        p     = norms / norms.sum()
        ent   = -np.sum(p * np.log2(p + 1e-12))
        entropy_score = float(np.clip(ent / np.log2(len(p)), 0, 1))

        chroma_std = float(np.mean(np.std(chroma, axis=1)))
        format_consistency = float(np.clip(1.0 - chroma_std, 0, 1))

        frequency_profile = float(np.clip(float(np.mean(contrast)) / 40.0, 0, 1))

        return {
            'entropy_score':      round(entropy_score, 4),
            'format_consistency': round(format_consistency, 4),
            'frequency_profile':  round(frequency_profile, 4),
        }
    except Exception as e:
        print(f'[ERROR] Breakdown computation failed: {e}')
        return {'entropy_score': 0.0, 'format_consistency': 0.0, 'frequency_profile': 0.0}



@app.route('/auth/register', methods=['POST'])
@limiter.limit('10 per hour')
def register():
    data     = request.get_json(force=True) or {}
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    sec_q    = (data.get('security_question') or '').strip()
    sec_a    = (data.get('security_answer') or '').strip().lower()

    err = validate_username(username)
    if err: return jsonify({'error': err}), 400
    err = validate_password(password)
    if err: return jsonify({'error': err}), 400
    if not sec_q or not sec_a:
        return jsonify({'error': 'Security question and answer are required.'}), 400

    users = load_users()
    uh = hash_username(username)
    if uh in users:
        return jsonify({'error': 'Registration failed. Please try a different username.'}), 409

    users[uh] = {
        'password':          hash_password(password),
        'security_question': sec_q,
        'security_answer':   bcrypt.hashpw(sec_a.encode(), bcrypt.gensalt()).decode(),
        'avatar':            '🎵',
        'history':           [],
        'created_at':        datetime.utcnow().isoformat(),
        'last_login':        None,
        'failed_attempts':   0,
        'locked_until':      None,
    }
    save_users(users)
    session['user_hash'] = uh
    session.permanent = True
    return jsonify({'ok': True}), 201


@app.route('/auth/login', methods=['POST'])
@limiter.limit('20 per 10 minutes')
def login():
    data     = request.get_json(force=True) or {}
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''

    if not username or not password:
        return jsonify({'error': 'Invalid credentials.'}), 401

    users = load_users()
    uh    = hash_username(username)
    user  = users.get(uh)
    if not user:
        bcrypt.checkpw(b'dummy', bcrypt.hashpw(b'dummy', bcrypt.gensalt()))
        return jsonify({'error': 'Invalid credentials.'}), 401

    if user.get('locked_until'):
        lock_until = datetime.fromisoformat(user['locked_until'])
        if datetime.utcnow() < lock_until:
            remaining = int((lock_until - datetime.utcnow()).total_seconds() / 60) + 1
            return jsonify({'error': f'Account locked. Try again in {remaining} minute(s).'}), 429
        user['failed_attempts'] = 0
        user['locked_until']    = None

    if not check_password(password, user['password']):
        user['failed_attempts'] = user.get('failed_attempts', 0) + 1
        if user['failed_attempts'] >= LOCKOUT_ATTEMPTS:
            user['locked_until'] = (datetime.utcnow() + timedelta(minutes=LOCKOUT_MINS)).isoformat()
            save_users(users)
            return jsonify({'error': f'Too many failed attempts. Account locked for {LOCKOUT_MINS} minutes.'}), 429
        save_users(users)
        return jsonify({'error': 'Invalid credentials.'}), 401

    user['failed_attempts'] = 0
    user['locked_until']    = None
    user['last_login']      = datetime.utcnow().isoformat()
    save_users(users)
    session['user_hash'] = uh
    session.permanent = True
    return jsonify({'ok': True}), 200


@app.route('/auth/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({'ok': True}), 200


@app.route('/auth/me', methods=['GET'])
@login_required
def me():
    users = load_users()
    user  = users.get(session['user_hash'], {})
    return jsonify({
        'ok':           True,
        'avatar':       user.get('avatar', '🎵'),
        'display_name': 'AudioGuard User',
        'history':      user.get('history', []),
    }), 200


@app.route('/auth/check-username', methods=['POST'])
@limiter.limit('30 per minute')
def check_username():
    data     = request.get_json(force=True) or {}
    username = (data.get('username') or '').strip()
    err      = validate_username(username)
    if err:
        return jsonify({'available': False, 'error': err}), 200
    users = load_users()
    return jsonify({'available': hash_username(username) not in users}), 200


@app.route('/auth/forgot-question', methods=['POST'])
@limiter.limit('10 per 10 minutes')
def forgot_question():
    data     = request.get_json(force=True) or {}
    username = (data.get('username') or '').strip()
    users    = load_users()
    user     = users.get(hash_username(username))
    if not user:
        return jsonify({'error': 'If that account exists, the security question is on file.'}), 404
    return jsonify({'security_question': user.get('security_question', '')}), 200


@app.route('/auth/reset-password', methods=['POST'])
@limiter.limit('5 per 10 minutes')
def reset_password():
    data     = request.get_json(force=True) or {}
    username = (data.get('username') or '').strip()
    answer   = (data.get('security_answer') or '').strip().lower()
    new_pwd  = data.get('new_password') or ''

    err = validate_password(new_pwd)
    if err: return jsonify({'error': err}), 400

    users = load_users()
    user  = users.get(hash_username(username))
    if not user:
        return jsonify({'error': 'Invalid credentials.'}), 401
    if not bcrypt.checkpw(answer.encode(), user['security_answer'].encode()):
        return jsonify({'error': 'Invalid credentials.'}), 401

    user['password']        = hash_password(new_pwd)
    user['failed_attempts'] = 0
    user['locked_until']    = None
    save_users(users)
    return jsonify({'ok': True}), 200


@app.route('/auth/change-password', methods=['POST'])
@login_required
def change_password():
    data    = request.get_json(force=True) or {}
    old_pwd = data.get('old_password') or ''
    new_pwd = data.get('new_password') or ''

    err = validate_password(new_pwd)
    if err: return jsonify({'error': err}), 400

    users = load_users()
    user  = users.get(session['user_hash'])
    if not user or not check_password(old_pwd, user['password']):
        return jsonify({'error': 'Current password is incorrect.'}), 401

    user['password'] = hash_password(new_pwd)
    save_users(users)
    return jsonify({'ok': True}), 200


@app.route('/auth/update-security', methods=['POST'])
@login_required
def update_security():
    data  = request.get_json(force=True) or {}
    pwd   = data.get('password') or ''
    new_q = (data.get('security_question') or '').strip()
    new_a = (data.get('security_answer') or '').strip().lower()

    if not new_q or not new_a:
        return jsonify({'error': 'Question and answer required.'}), 400

    users = load_users()
    user  = users.get(session['user_hash'])
    if not user or not check_password(pwd, user['password']):
        return jsonify({'error': 'Password is incorrect.'}), 401

    user['security_question'] = new_q
    user['security_answer']   = bcrypt.hashpw(new_a.encode(), bcrypt.gensalt()).decode()
    save_users(users)
    return jsonify({'ok': True}), 200


@app.route('/auth/update-avatar', methods=['POST'])
@login_required
def update_avatar():
    data   = request.get_json(force=True) or {}
    avatar = data.get('avatar') or '🎵'
    users  = load_users()
    user   = users.get(session['user_hash'])
    if not user:
        return jsonify({'error': 'User not found.'}), 404
    user['avatar'] = avatar
    save_users(users)
    return jsonify({'ok': True}), 200




@app.route('/analyze', methods=['POST'])
@login_required
def analyze():
    if model is None:
        return jsonify({'error': 'Model not loaded. Check model/lstm_model.h5.'}), 500
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded.'}), 400

    f = request.files['file']
    if not f.filename or not f.filename.lower().endswith(('.wav', '.mp3')):
        return jsonify({'error': 'Only .wav and .mp3 files are supported.'}), 400

    suffix   = '.wav' if f.filename.lower().endswith('.wav') else '.mp3'
    tmp_path = os.path.join(tempfile.gettempdir(), f'ag_{uuid.uuid4().hex}{suffix}')
    try:
        f.save(tmp_path)

        features = extract_features(tmp_path)
        if features is None:
            return jsonify({'error': 'Feature extraction failed. Check the audio file.'}), 500

        x = features.reshape(1, MAX_LEN, N_MFCC).astype(np.float32)

        # sigmoid output: >0.5 = FAKE, <=0.5 = REAL
        raw_score = float(model.predict(x, verbose=0)[0][0])

        if raw_score > 0.5:
            pred_label = 'FAKE'
            confidence = raw_score
        else:
            pred_label = 'REAL'
            confidence = 1.0 - raw_score

        uncertain = confidence < 0.60

        print(f'[DEBUG] file={f.filename} raw_score={raw_score:.4f} '
              f'pred={pred_label} conf={confidence:.4f} uncertain={uncertain}')

        breakdown = compute_breakdown(tmp_path)

        users = load_users()
        user  = users.get(session['user_hash'])
        if user is not None:
            entry = {
                'filename':   f.filename,
                'prediction': pred_label,
                'confidence': round(confidence, 4),
                'uncertain':  uncertain,
                'breakdown':  breakdown,
                'timestamp':  datetime.utcnow().isoformat(),
            }
            hist = user.get('history', [])
            hist.insert(0, entry)
            user['history'] = hist[:MAX_HISTORY]
            save_users(users)

        return jsonify({
            'prediction': pred_label,
            'confidence': round(confidence, 4),
            'uncertain':  uncertain,
            'breakdown':  breakdown,
        }), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Analysis error: {str(e)}'}), 500
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)




@app.route('/debug/model-info', methods=['GET'])
def model_info():
    if model is None:
        return jsonify({'error': 'Model not loaded.'}), 500
    try:
        import tensorflow as tf
        layers = [{'name': l.name, 'type': type(l).__name__} for l in model.layers]
    except Exception:
        layers = []
    return jsonify({
        'model_type':     'Keras LSTM (TensorFlow)',
        'input_shape':    [None, MAX_LEN, N_MFCC],
        'output':         'sigmoid — >0.5 = FAKE, <=0.5 = REAL',
        'sample_rate':    SAMPLE_RATE,
        'duration_secs':  DURATION,
        'n_mfcc':         N_MFCC,
        'max_len_frames': MAX_LEN,
        'layers':         layers,
    }), 200



if __name__ == '__main__':
    os.makedirs(os.path.join(os.path.dirname(__file__), 'model'), exist_ok=True)
    if not os.path.exists(USERS_PATH):
        save_users({})
    print('[INFO] AudioGuard backend starting on http://127.0.0.1:5000')
    app.run(debug=True, host='127.0.0.1', port=5000)
