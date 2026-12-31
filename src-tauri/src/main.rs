use serde_json::{json, Value};
use std::{
    fs,
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
    sync::Mutex,
    time::Duration,
};
use tauri::{async_runtime, http::Response, AppHandle, Manager};

struct Worker {
    child: Child,
    output: BufReader<ChildStdout>,
}

impl Worker {
    fn start(runtime: &Path, data: &Path) -> io::Result<Self> {
        let bin = runtime.join("bin");
        let mut child = Command::new(bin.join("python3.12"))
            .args(["-E", "-s", "-B", "-u", "-X", "utf8"])
            .arg(runtime.join("desktop.py"))
            .current_dir(data)
            .env("GALATEA_DATA_DIR", data)
            .env("CODEX_PATH", bin.join("codex"))
            .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
            .env_remove("NODE_OPTIONS")
            .env_remove("NODE_PATH")
            .env_remove("OPENAI_API_KEY")
            .env_remove("CODEX_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let output = BufReader::new(child.stdout.take().unwrap());
        Ok(Self { child, output })
    }

    fn exchange(&mut self, request: Value) -> io::Result<Value> {
        writeln!(self.child.stdin.as_mut().unwrap(), "{request}")?;
        let mut line = String::new();
        self.output.read_line(&mut line)?;
        Ok(serde_json::from_str(&line)?)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // EOF lets the workflow pause running jobs and stop its own children.
        drop(self.child.stdin.take());
        for _ in 0..100 {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Studio {
    runtime: PathBuf,
    data: PathBuf,
    worker: Mutex<Option<Worker>>,
}

impl Studio {
    // Hold the lock for a whole exchange so concurrent previews never swap replies.
    fn request(&self, action: &str, data: Value) -> Result<Value, String> {
        let mut worker = self.worker.lock().map_err(|_| "工作流已停止")?;
        if worker.is_none() {
            *worker = Some(
                Worker::start(&self.runtime, &self.data)
                    .map_err(|e| format!("无法启动内置工作流，请检查应用是否完整。{e}"))?,
            );
        }
        let request = json!({"action": action, "data": data});
        let reply = worker.as_mut().unwrap().exchange(request).map_err(|e| {
            worker.take();
            format!("工作流连接中断，请重试。{e}")
        })?;
        match reply.get("error").and_then(Value::as_str) {
            Some(message) => Err(message.into()),
            None => Ok(reply["result"].clone()),
        }
    }
}

#[tauri::command]
async fn studio(app: AppHandle, action: String, data: Value) -> Result<Value, String> {
    async_runtime::spawn_blocking(move || app.state::<Studio>().request(&action, data))
        .await
        .map_err(|e| e.to_string())?
}

// Binary IPC avoids base64 copies and grants the webview no filesystem access.
#[tauri::command]
async fn model_bytes(
    app: AppHandle,
    body: String,
    head: String,
    token: Option<String>,
    source: Option<String>,
) -> Result<tauri::ipc::Response, String> {
    async_runtime::spawn_blocking(move || {
        let action = if token.is_some() { "action_path" } else { "model_path" };
        let path = app.state::<Studio>().request(
            action,
            json!({"body":body, "head":head, "token":token, "source":source}),
        )?;
        let bytes = fs::read(path.as_str().ok_or("模型路径无效")?).map_err(|e| e.to_string())?;
        Ok(tauri::ipc::Response::new(bytes))
    })
    .await
    .map_err(|e| e.to_string())?
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let data = app.path().app_data_dir()?;
            fs::create_dir_all(&data)?;
            app.manage(Studio {
                runtime: app.path().resource_dir()?.join("runtime"),
                data,
                worker: Mutex::new(None),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![studio, model_bytes])
        .register_asynchronous_uri_scheme_protocol("artwork", |ctx, req, responder| {
            let app = ctx.app_handle().clone();
            let key = req.uri().path().trim_start_matches('/').to_owned();
            async_runtime::spawn_blocking(move || {
                let content_type = if key.ends_with(".jpg") {
                    "image/jpeg"
                } else {
                    "image/png"
                };
                let bytes = app
                    .state::<Studio>()
                    .request("image", json!({"key":key}))
                    .ok()
                    .and_then(|path| fs::read(path.as_str()?).ok());
                let response = Response::builder()
                    .status(if bytes.is_some() { 200 } else { 404 })
                    .header("Content-Type", content_type)
                    .header("Cache-Control", "no-store")
                    .body(bytes.unwrap_or_default())
                    .unwrap();
                responder.respond(response);
            });
        })
        .build(tauri::generate_context!())
        .expect("无法启动 Galatea Studio")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                if let Ok(mut worker) = app.state::<Studio>().worker.lock() {
                    worker.take();
                }
            }
        });
}
