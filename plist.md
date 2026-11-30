
cd /Users/taku-0123/Work/code/github/MindMemOS
make dev-core

确认 Docker 依赖健康后：

launchctl bootstrap "gui/$(id -u)" \
  "/Users/taku-0123/Work/code/github/MindMemOS/com.mindmemos.api.plist"

查看状态：

launchctl print "gui/$(id -u)/com.mindmemos.api"
curl -fsS http://127.0.0.1:8000/healthz

停止服务：

launchctl bootout "gui/$(id -u)/com.mindmemos.api"