# test_build.py
from flask import Flask
from flask_socketio import SocketIO
from gevent import pywsgi
from geventwebsocket.handler import WebSocketHandler

app = Flask(__name__)
# We explicitly set the async_mode here for the test
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='gevent')

@app.route("/")
def index():
    return "Test server is running!"

if __name__ == '__main__':
    server = pywsgi.WSGIServer(('0.0.0.0', 5001), app, handler_class=WebSocketHandler)
    print("--- TEST SERVER RUNNING ON PORT 5001 ---")
    server.serve_forever()