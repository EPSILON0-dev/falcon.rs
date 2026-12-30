use crate::{MAX_NEW, cli::Args, cpu, gguf::Model, tokenizer::Tokenizer};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, OriginalUri, State},
    http::StatusCode,
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    error::Error,
    io,
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::{
    net::{TcpListener, TcpSocket},
    sync::{mpsc, oneshot},
};
use tokio_stream::wrappers::ReceiverStream;

const MODEL: &str = "falcon-h1-tiny-90m";
const GPU_FAILED: &str = "The GPU failed; restart the server";
type Events = mpsc::Sender<Result<Event, Infallible>>;
struct Job {
    path: String,
    body: Value,
    reply: oneshot::Sender<Response>,
}

fn error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({"error":{"message":message,"code":status.as_u16()}})),
    )
        .into_response()
}

fn gpu_failed() -> Response {
    error(StatusCode::SERVICE_UNAVAILABLE, GPU_FAILED)
}

#[derive(Clone)]
struct App {
    queue: mpsc::Sender<Job>,
    // Set once the GPU engine has stopped for good.
    failed: Arc<AtomicBool>,
}

async fn health(State(app): State<App>) -> Response {
    if app.failed.load(Ordering::Relaxed) {
        return gpu_failed();
    }
    Json(json!({"status":"ok"})).into_response()
}

async fn submit(
    State(app): State<App>,
    OriginalUri(uri): OriginalUri,
    Json(body): Json<Value>,
) -> Response {
    // A job that passes this check just before the failure is still answered:
    // the inference loop refuses everything left in the queue.
    if app.failed.load(Ordering::Relaxed) {
        return gpu_failed();
    }
    let (reply, rx) = oneshot::channel();
    if app
        .queue
        .try_send(Job {
            path: uri.path().into(),
            body,
            reply,
        })
        .is_err()
    {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Inference queue unavailable",
        );
    }
    rx.await
        .unwrap_or_else(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "Inference failed"))
}

fn prompt(
    context: usize,
    body: &Value,
    chat: bool,
    tok: &Tokenizer,
) -> Result<(Vec<usize>, usize, bool), &'static str> {
    let mut ids = vec![];
    if chat {
        let messages = body["messages"]
            .as_array()
            .filter(|m| !m.is_empty())
            .ok_or("Expected nonempty messages")?;
        let mut turns = vec![];
        for message in messages {
            let role = message["role"]
                .as_str()
                .filter(|r| matches!(*r, "user" | "system" | "assistant"))
                .ok_or("Invalid role")?;
            turns.push((
                role,
                message["content"].as_str().ok_or("Expected text content")?,
            ));
        }
        ids = tok.messages(&turns);
    } else {
        tok.encode(
            body["prompt"].as_str().ok_or("Expected string prompt")?,
            &mut ids,
        );
    }
    if ids.is_empty() || ids.len() >= context {
        return Err("Prompt must be nonempty and leave room for generation");
    }
    let available = context - ids.len();
    let limit = match body
        .get("max_completion_tokens")
        .or(body.get("max_tokens"))
        .or(body.get("n_predict"))
    {
        None => MAX_NEW.min(available),
        Some(v) => match v.as_i64() {
            Some(-1) => available,
            Some(n) if n > 0 && n <= available as i64 => n as usize,
            _ => return Err("Invalid generation limit or context exceeded"),
        },
    };
    let stream = match body.get("stream") {
        None => false,
        Some(v) => v.as_bool().ok_or("Expected boolean stream")?,
    };
    Ok((ids, limit, stream))
}

fn event(tx: &Events, data: String) -> bool {
    tx.try_send(Ok(Event::default().data(data))).is_ok()
}

// A sampled token waiting to be sent. A stop token is not part of the text and
// is None; end is the finish reason of a sequence's last one.
struct Output {
    token: Option<usize>,
    end: Option<&'static str>,
}

struct Sequence<'a> {
    ids: Vec<usize>,
    pos: usize,
    limit: usize,
    generated: usize,
    cpu: Option<cpu::Engine<'a>>,
    chat: bool,
    native: bool,
    request_id: String,
    created: u64,
    events: Option<Events>,
    reply: Option<oneshot::Sender<Response>>,
    text: String,
    pending: Vec<u8>,
    output: Option<Output>,
}

impl<'a> Sequence<'a> {
    fn start(job: Job, model: &'a Model, tok: &Tokenizer, cpu: bool, args: &Args) -> Option<Self> {
        let Job { path, body, reply } = job;
        let chat = path == "/v1/chat/completions";
        let native = path == "/completion";
        let (ids, limit, stream) = match prompt(args.context_length as usize, &body, chat, tok) {
            Ok(opts) => opts,
            Err(msg) => {
                let _ = reply.send(error(StatusCode::BAD_REQUEST, msg));
                return None;
            }
        };
        let time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let request_id = format!(
            "{}-{}",
            if chat { "chatcmpl" } else { "cmpl" },
            time.as_nanos()
        );

        let created = time.as_secs();
        let mut seq = Self {
            ids,
            pos: 0,
            limit,
            generated: 0,
            cpu: cpu.then(|| cpu::Engine::with_format(&model.weights, args.kv_cache_format)),
            chat,
            native,
            request_id,
            created,
            events: None,
            reply: Some(reply),
            text: String::new(),
            pending: vec![],
            output: None,
        };
        if stream {
            let (tx, rx) = mpsc::channel(limit + 4);
            seq.reply
                .take()?
                .send(Sse::new(ReceiverStream::new(rx)).into_response())
                .ok()?;
            seq.events = Some(tx);
            if chat {
                event(
                    seq.events.as_ref().unwrap(),
                    seq.envelope(
                        json!({"index":0,"delta":{"role":"assistant"},"finish_reason":null}),
                    )
                    .to_string(),
                );
            }
        }
        Some(seq)
    }
    fn envelope(&self, choice: Value) -> Value {
        let chat = self.chat;
        let stream = self.events.is_some();
        let request_id = &self.request_id;
        let created = self.created;

        json!({"id":request_id,"created":created,"model":MODEL,
        "object":if !chat {"text_completion"} else if stream {"chat.completion.chunk"} else {"chat.completion"},
        "choices":[choice]})
    }

    fn cancelled(&self) -> bool {
        self.events.as_ref().is_some_and(Events::is_closed)
            || self.reply.as_ref().is_some_and(oneshot::Sender::is_closed)
    }
    fn sampling(&self) -> bool {
        self.pos + 1 == self.ids.len()
    }

    // What the next step depends on. Returns true when the sequence has ended
    // and its slot can be recycled; emit sends the token later.
    fn advance(&mut self, id: usize) -> bool {
        self.pos += 1;
        if self.pos < self.ids.len() {
            return false;
        }
        let output = if matches!(id, 11 | 16 | 228) {
            Output {
                token: None,
                end: Some("stop"),
            }
        } else {
            self.generated += 1;
            self.ids.push(id);
            Output {
                token: Some(id),
                end: (self.generated == self.limit).then_some("length"),
            }
        };
        let ended = output.end.is_some();
        self.output = Some(output);
        ended
    }

    // Ends a request the engine can no longer compute. A stream has its status
    // already, so it gets an error event instead of a finish reason.
    fn fail(mut self) {
        if let Some(tx) = &self.events {
            let error = json!({"error":{"message":GPU_FAILED,"code":503}});
            event(tx, error.to_string());
        } else if let Some(reply) = self.reply.take() {
            let _ = reply.send(gpu_failed());
        }
    }

    // Sends the waiting token. Returns false if the client no longer takes it.
    fn emit(&mut self, model: &Model, tok: &Tokenizer) -> bool {
        let Some(Output { token, end }) = self.output.take() else {
            return true;
        };
        let (chat, native) = (self.chat, self.native);
        let stream = self.events.is_some();
        let count = self.ids.len() - self.generated;
        if let Some(id) = token {
            self.pending.extend(tok.decode(&model.tokens[id]));
            // Wait for the rest of a split character.
            if end.is_none()
                && std::str::from_utf8(&self.pending).is_err_and(|e| e.error_len().is_none())
            {
                return true;
            }
        }
        let piece = String::from_utf8_lossy(&self.pending);
        if !piece.is_empty() {
            if let Some(tx) = &self.events {
                let chunk = if native {
                    json!({"content":piece,"stop":false})
                } else if chat {
                    self.envelope(json!({"index":0,"delta":{"content":piece},"finish_reason":null}))
                } else {
                    self.envelope(json!({"index":0,"text":piece,"finish_reason":null}))
                };
                if !event(tx, chunk.to_string()) {
                    return false;
                }
            } else {
                self.text.push_str(&piece);
            }
        }
        self.pending.clear();

        let Some(reason) = end else {
            return true;
        };
        let generated = self.generated;
        let text = &self.text;
        let mut result = if native {
            json!({"content":text,"stop":true,"stop_type":if reason=="length" {"limit"} else {"eos"},"tokens_predicted":generated,"tokens_evaluated":count,"model":MODEL})
        } else if !chat {
            self.envelope(json!({"index":0,"text":text,"finish_reason":reason}))
        } else if stream {
            self.envelope(json!({"index":0,"delta":{},"finish_reason":reason}))
        } else {
            self.envelope(
            json!({"index":0,"message":{"role":"assistant","content":text},"finish_reason":reason}),
        )
        };
        if let Some(tx) = &self.events {
            event(tx, result.to_string());
            if !native {
                event(tx, "[DONE]".into());
            }
        } else {
            if !native {
                result["usage"] = json!({"prompt_tokens":count,"completion_tokens":generated,"total_tokens":count+generated});
            }
            let _ = self
                .reply
                .take()
                .unwrap()
                .send(Json(result).into_response());
        }

        true
    }
}

// Send the tokens of the last step: those of ended sequences, then the rest.
fn emit_all(
    slots: &mut [Option<Sequence>],
    ended: &mut Vec<Sequence>,
    model: &Model,
    tok: &Tokenizer,
) {
    for mut seq in ended.drain(..) {
        seq.emit(model, tok);
    }
    for slot in slots {
        if slot.as_mut().is_some_and(|seq| !seq.emit(model, tok)) {
            *slot = None;
        }
    }
}

// TcpListener::bind, but with a longer accept queue than its 128: the kernel drops
// the connections that do not fit, and those clients retry about 1 s later.
fn listen(ip: &str, port: u16, backlog: u32) -> io::Result<TcpListener> {
    let address = SocketAddr::new(ip.parse().map_err(io::Error::other)?, port);
    // --server-ip only takes IPv4 addresses.
    let socket = TcpSocket::new_v4()?;
    socket.set_reuseaddr(true)?;
    socket.bind(address)?;
    socket.listen(backlog)
}

pub fn run(
    model: &Model,
    tok: &Tokenizer,
    target: Option<usize>,
    args: &Args,
    port: u16,
) -> Result<(), Box<dyn Error>> {
    let batch = args.batch_size as usize;
    let context = args.context_length;
    let cpu = target.is_none();
    let mut gpu = target
        .map(|d| crate::cuda::Engine::from_args(&model.weights, batch, d, args))
        .transpose()?;
    let runtime = tokio::runtime::Runtime::new()?;
    let (tx, mut rx) = mpsc::channel::<Job>(batch.max(128));
    let failed = Arc::new(AtomicBool::new(false));
    let state = App {
        queue: tx,
        failed: failed.clone(),
    };
    let app=Router::new()
        .route("/health",get(health))
        .route("/v1/models",get(async ||Json(json!({"object":"list","data":[{"id":MODEL,"object":"model","created":0,"owned_by":"local"}]}))))
        .route("/completion",post(submit))
        .route("/v1/completions",post(submit))
        .route("/v1/chat/completions",post(submit))
        .layer(DefaultBodyLimit::max(256*1024)).with_state(state);
    let backlog = batch.max(1024) as u32;
    let listener = runtime.block_on(async { listen(&args.server_ip, port, backlog) })?;
    eprintln!(
        "Listening on http://{} ({batch} slots, {context} tokens each)",
        listener.local_addr()?
    );
    let server = runtime.spawn(async move { axum::serve(listener, app).await });

    let mut slots: Vec<Option<Sequence>> = (0..batch).map(|_| None).collect();
    // Sequences that have left their slot with a token still to send.
    let mut ended = Vec::new();
    loop {
        for slot in &mut slots {
            if slot.as_ref().is_some_and(Sequence::cancelled) {
                *slot = None;
            }
        }
        if slots.iter().all(Option::is_none) {
            emit_all(&mut slots, &mut ended, model, tok);
            let Some(job) = rx.blocking_recv() else {
                break;
            };
            slots[0] = Sequence::start(job, model, tok, cpu, args);
        }
        for slot in slots.iter_mut().filter(|s| s.is_none()) {
            let Ok(job) = rx.try_recv() else {
                break;
            };
            if !job.reply.is_closed() {
                *slot = Sequence::start(job, model, tok, cpu, args);
            }
        }
        // Prefill and generation share a forward pass, one token per slot.
        let mut rows = Vec::with_capacity(batch);
        let mut sample = false;
        for (i, slot) in slots.iter().enumerate() {
            if let Some(seq) = slot {
                rows.push((i, seq.pos, seq.ids[seq.pos]));
                sample |= seq.sampling();
            }
        }
        let output = if let Some(engine) = &mut gpu {
            // The GPU computes this step while the last one's tokens are sent.
            let submitted = engine.submit(&rows, sample);
            emit_all(&mut slots, &mut ended, model, tok);
            match submitted.and_then(|_| engine.collect()) {
                Ok(tokens) => tokens,
                Err(err) if engine.failed() => {
                    eprintln!("GPU failed: {err}\nRefusing all requests; restart the server");
                    break;
                }
                Err(err) => {
                    eprintln!("Batch failed: {err}");
                    slots.fill_with(|| None);
                    continue;
                }
            }
        } else {
            emit_all(&mut slots, &mut ended, model, tok);
            rows.iter()
                .map(|&(i, _, id)| match &mut slots[i] {
                    Some(seq) => {
                        let sample = seq.sampling();
                        seq.cpu.as_mut().unwrap().step(id, sample) as i32
                    }
                    None => 0,
                })
                .collect()
        };
        for ((i, _, _), id) in rows.into_iter().zip(output) {
            // A slot is empty if its client left while the step ran.
            if let Some(seq) = &mut slots[i]
                && seq.advance(id as usize)
            {
                ended.extend(slots[i].take());
            }
        }
    }
    // The engine is not called again. The process stays up for /health, and the
    // requests that were running, queued or about to be queued get an error.
    if gpu.as_ref().is_some_and(crate::cuda::Engine::failed) {
        failed.store(true, Ordering::Relaxed);
        slots.into_iter().flatten().for_each(Sequence::fail);
        while let Some(job) = rx.blocking_recv() {
            let _ = job.reply.send(gpu_failed());
        }
    }
    runtime.block_on(server)??;
    Ok(())
}

// A running request as the inference loop holds it, without a model.
#[cfg(test)]
fn running(events: Option<Events>, reply: Option<oneshot::Sender<Response>>) -> Sequence<'static> {
    Sequence {
        ids: vec![0],
        pos: 0,
        limit: 1,
        generated: 0,
        cpu: None,
        chat: false,
        native: false,
        request_id: String::new(),
        created: 0,
        events,
        reply,
        text: String::new(),
        pending: vec![],
        output: None,
    }
}

#[test]
fn gpu_failure() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (queue, mut jobs) = mpsc::channel(1);
    let app = App {
        queue,
        failed: Arc::new(AtomicBool::new(false)),
    };
    let status = |response: Response| response.status();
    assert_eq!(
        status(runtime.block_on(health(State(app.clone())))),
        StatusCode::OK
    );
    app.failed.store(true, Ordering::Relaxed);
    assert_eq!(
        status(runtime.block_on(health(State(app.clone())))),
        StatusCode::SERVICE_UNAVAILABLE
    );
    // Refused without being queued.
    let uri = OriginalUri("/completion".parse().unwrap());
    let refused = runtime.block_on(submit(State(app), uri, Json(json!({}))));
    assert_eq!(status(refused), StatusCode::SERVICE_UNAVAILABLE);
    assert!(jobs.try_recv().is_err());

    // Running requests: a status for a waiting one, an error event in a stream.
    let (reply, mut response) = oneshot::channel();
    running(None, Some(reply)).fail();
    assert_eq!(
        status(response.try_recv().unwrap()),
        StatusCode::SERVICE_UNAVAILABLE
    );
    let (events, mut stream) = mpsc::channel(1);
    running(Some(events), None).fail();
    assert!(stream.try_recv().is_ok());
    assert!(stream.try_recv().is_err());
}

#[test]
#[ignore = "requires local GGUF"]
fn context_budget() {
    use crate::CONTEXT;
    let model = crate::gguf::load(&std::fs::read(crate::model_path().unwrap()).unwrap()).unwrap();
    let tok = Tokenizer::new(&model.tokens, &model.merges);
    let text = " a".repeat(CONTEXT - 1);
    let (ids, limit, _) = prompt(
        crate::CONTEXT,
        &json!({"prompt":text,"n_predict":-1}),
        false,
        &tok,
    )
    .unwrap();
    assert_eq!((ids.len(), limit), (CONTEXT - 1, 1));
    assert!(
        prompt(
            crate::CONTEXT,
            &json!({"prompt":text,"max_tokens":2}),
            false,
            &tok
        )
        .is_err()
    );
    assert!(
        prompt(
            crate::CONTEXT,
            &json!({"prompt":" a".repeat(CONTEXT)}),
            false,
            &tok
        )
        .is_err()
    );
}
