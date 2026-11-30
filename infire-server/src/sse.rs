use rand::Rng;

type Error = String;

const PADDING_CHARSET: &str = "abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmn";

#[derive(serde::Serialize)]
/// Add padding to an event.
struct WithRandomNoise<'a, T: serde::Serialize> {
    #[serde(flatten)]
    response: &'a T,

    #[serde(rename = "p")]
    padding: &'static str,
}

/// Vary SSE event sizes with random padding.
fn gen_padding() -> &'static str {
    let mut rng = rand::rng();
    let pad = rng.random_range(0..PADDING_CHARSET.len());

    &PADDING_CHARSET[0..pad]
}

pub fn event<T: serde::Serialize>(response: &T) -> Result<String, Error> {
    let padding = gen_padding();
    let event_with_padding = WithRandomNoise { padding, response };

    let data = serde_json::to_string(&event_with_padding)
        .map_err(|err| format!("failed to serialize output: {err}"))?;
    Ok(event_raw(&data))
}

pub fn event_raw(event: &str) -> String {
    format!("data: {}\n\n", event)
}

pub fn done() -> String {
    "data: [DONE]\n\n".to_owned()
}
