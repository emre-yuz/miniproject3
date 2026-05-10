import gradio as gr
import torch
from transformers import pipeline
from diffusers import StableDiffusionPipeline

class HuggingFaceTasks:
    def __init__(self):
        print("Initializing Hugging Face Tasks... (This may take a few minutes)")
        
        self.device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_index = 0 if torch.cuda.is_available() else -1
        print(f"Using device: {self.device_name}")

        self.asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=self.device_index)
        self.chat = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-360M-Instruct", device=self.device_index)

        # Use float16 on GPU for speed, float32 on CPU
        dtype = torch.float16 if self.device_name == "cuda" else torch.float32
        self.image_gen = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=dtype
        ).to(self.device_name)
        
        self.image_gen.safety_checker = None
        
        # Prevent "invalid value encountered in cast" NaN errors on GPU
        if self.device_name == "cuda":
            self.image_gen.vae.to(dtype=torch.float32)

        print("Initialization complete!")

    def extract_content(self, content):
        if isinstance(content, str):
            return content
        elif isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(item["text"])
                else:
                    parts.append(str(item))
            return " ".join(parts)
        else:
            return str(content)

    def run_text_gen(self, prompt, history):
        if not prompt:
            return history, ""
        if history is None:
            history = []

        chat_messages = [
            {"role": "system", "content": "You are RoboMunch, an artist chatbot. Keep responses concise."}
        ]
        for msg in history:
            if hasattr(msg, 'role'):
                role = msg.role
                content = self.extract_content(msg.content)
            else:
                role = msg["role"]
                content = self.extract_content(msg["content"])
            chat_messages.append({"role": role, "content": content})

        chat_messages.append({"role": "user", "content": prompt})

        try:
            output = self.chat(
                chat_messages,
                max_new_tokens=100,
                max_length=None,
                clean_up_tokenization_spaces=False
            )
            response_data = output[0]['generated_text']
            if isinstance(response_data, list):
                last = response_data[-1]
                bot_reply = self.extract_content(last.get('content', '')) if isinstance(last, dict) else str(last)
            else:
                bot_reply = str(response_data)
                if "<|im_start|>assistant" in bot_reply:
                    bot_reply = bot_reply.split("<|im_start|>assistant")[-1].split("<|im_end|>")[0].strip()

            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": bot_reply})
            return history, ""

        except Exception as e:
            print(f"Text Generation Error: {e}")
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": "Error generating response."})
            return history, ""

    def run_image_gen(self, prompt):
        if not prompt:
            return None
        try:
            return self.image_gen(prompt).images[0]
        except Exception as e:
            print(f"Image Generation Error: {e}")
            return None

    def run_asr(self, audio_path):
        if not audio_path:
            return ""
        try:
            return self.asr(audio_path)['text']
        except Exception as e:
            print(f"Transcription Error: {e}")
            return "Could not transcribe audio."


tasks = HuggingFaceTasks()

# ── Custom JavaScript for Permissions, Audio, and Instant UI ──
custom_js = """
function() {
    // 1. Force the browser to ask for Microphone Permissions immediately
    navigator.mediaDevices.getUserMedia({ audio: true })
        .then(function(stream) {
            console.log("Microphone access granted.");
            // Stop the stream immediately so Gradio's mic button can use it later
            stream.getTracks().forEach(track => track.stop());
        })
        .catch(function(err) {
            alert("Microphone access denied! Please allow microphone permissions in your browser to use the voice feature.");
            console.error("Mic error:", err);
        });

    // 2. Build the Audio Engine globally
    window.playRobotSound = function(isStart) {
        window.AudioContext = window.AudioContext || window.webkitAudioContext;
        if (!window.roboAudioCtx) {
            window.roboAudioCtx = new window.AudioContext();
        }
        
        // Browsers pause audio contexts until a user interacts. This forces it awake.
        if (window.roboAudioCtx.state === 'suspended') {
            window.roboAudioCtx.resume();
        }
        
        const osc = window.roboAudioCtx.createOscillator();
        const gain = window.roboAudioCtx.createGain();
        
        osc.type = 'square';
        osc.frequency.setValueAtTime(isStart ? 400 : 800, window.roboAudioCtx.currentTime);
        osc.frequency.setValueAtTime(isStart ? 800 : 400, window.roboAudioCtx.currentTime + 0.15);
        
        gain.gain.setValueAtTime(0.05, window.roboAudioCtx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.001, window.roboAudioCtx.currentTime + 0.15);
        
        osc.connect(gain);
        gain.connect(window.roboAudioCtx.destination);
        
        osc.start();
        osc.stop(window.roboAudioCtx.currentTime + 0.15);
    };

    // 3. Force the textbox to update by directly editing the HTML DOM
    window.showProcessingText = function() {
        let textareas = document.querySelectorAll('textarea');
        textareas.forEach(ta => {
            if(ta.placeholder && ta.placeholder.includes('Type your message here')) {
                ta.value = 'Processing audio... ⏳';
                // Fire an event so Gradio realizes we changed the text
                ta.dispatchEvent(new Event('input', { bubbles: true }));
            }
        });
    };
}
"""

# ── Styles ──
custom_css = """
body, .gradio-container {
    background-color: #1a1008 !important;
    font-family: 'Georgia', serif;
}

/* ── Hide ALL image toolbar overlay buttons ── */
.image-container > div > button,
.image-container > div > div > button,
[data-testid="image"] button,
.image-frame button,
.upload-container button.clear-button,
.icon-button-wrapper,
.image-button-group { display: none !important; }

/* ── Header ── */
#header-row {
    background: linear-gradient(180deg, #2a1a08 0%, #1a1008 100%);
    border-bottom: 2px solid #c8651a;
    padding: 12px 24px;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 20px;
}

/* ── Logo: circular, visible ── */
#logo-img img {
    border-radius: 50% !important;
    border: 3px solid #c8651a !important;
    object-fit: cover !important;
    width: 80px !important;
    height: 80px !important;
    background: #2a1a08 !important;
}
#logo-img {
    background: transparent !important;
    border: none !important;
    max-width: 86px !important;
}

/* ── ROBO MUNCH title ── */
#header-title p, #header-title {
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1 !important;
    text-align: left !important;
}
#header-title strong {
    display: block;
    color: #e8d5b0 !important;
    font-size: 2em !important;
    letter-spacing: 0.2em !important;
    font-family: 'Georgia', serif !important;
}
#header-title em {
    display: block;
    color: #c8651a !important;
    font-size: 2em !important;
    letter-spacing: 0.2em !important;
    font-style: normal !important;
    font-family: 'Georgia', serif !important;
    font-weight: bold !important;
}

/* ── Section titles ── */
.section-title p {
    color: #e8d5b0 !important;
    font-size: 1.1em !important;
    letter-spacing: 0.15em !important;
    text-align: center !important;
    text-transform: uppercase !important;
    border-bottom: 1px solid #c8651a !important;
    padding-bottom: 8px !important;
    margin: 0 0 14px 0 !important;
    font-family: 'Georgia', serif !important;
}

/* ── Panels ── */
.panel-col {
    background: #221508 !important;
    border: 1px solid #5a3510 !important;
    border-radius: 12px !important;
    padding: 16px !important;
}

/* ── Image output ── */
#image-output {
    border: 2px solid #c8651a !important;
    border-radius: 10px !important;
    background: #110a02 !important;
}

/* ── Textboxes ── */
textarea, input[type="text"] {
    background: #2e1c08 !important;
    color: #f0dfc0 !important;
    border: 1px solid #7a4820 !important;
    border-radius: 8px !important;
    font-family: 'Georgia', serif !important;
}
textarea:focus, input[type="text"]:focus {
    border-color: #c8651a !important;
    box-shadow: 0 0 0 2px rgba(200,101,26,0.25) !important;
}
textarea::placeholder, input::placeholder { color: #8a6040 !important; }

/* ── Buttons ── */
button.primary {
    background: #c8651a !important;
    color: #fff8f0 !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: bold !important;
    letter-spacing: 0.08em !important;
    transition: background 0.2s !important;
}
button.primary:hover { background: #e07820 !important; }

/* ── Chatbot: no bubble border lines ── */
.chatbot {
    background: #110a02 !important;
    border: 2px solid #c8651a !important;
    border-radius: 10px !important;
}
.message-wrap .message { border-top: none !important; border-bottom: none !important; }
.bubble-wrap { border-top: none !important; border-bottom: none !important; }
.message-row { border-top: none !important; border-bottom: none !important; }

/* ── Compact audio widget: show only the record button ── */
#voice-input {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    min-width: 56px !important;
    max-width: 56px !important;
    box-shadow: none !important;
}

/* Hide extra UI panels (waveform, playback controls, etc.) */
#voice-input > div { border: none !important; background: transparent !important; box-shadow: none !important; }
#voice-input .label-wrap,
#voice-input .waveform-container,
#voice-input .audio-container,
#voice-input .playback-container,
#voice-input .upload-container,
#voice-input .empty { display: none !important; }

/* Style ANY button Gradio decides to show as our orange circle */
/* CRITICAL: No "display: flex !important" here, so we don't force hidden buttons to appear */
#voice-input button {
    width: 52px !important;
    height: 52px !important;
    border-radius: 50% !important;
    background: #c8651a !important;
    border: none !important;
    cursor: pointer !important;
    color: transparent !important; /* Hides the Gradio text */
    overflow: hidden !important;
    transition: background 0.2s !important;
    position: relative !important;
}

#voice-input button:hover { 
    background: #e07820 !important; 
}

/* Hide Gradio's default SVGs */
#voice-input button svg { 
    display: none !important; 
}

/* Inject our custom mic icon into the exact center of the button */
#voice-input button::before {
    content: '' !important;
    position: absolute !important;
    top: 50% !important;
    left: 50% !important;
    transform: translate(-50%, -50%) !important;
    width: 26px !important;
    height: 26px !important;
    background-image: url('file=mic_button.png') !important;
    background-size: contain !important;
    background-repeat: no-repeat !important;
    background-position: center !important;
    filter: brightness(10) !important;
}

/* The pulsing red state, controlled purely by our JavaScript */
#voice-input.is-recording button {
    background: #e03020 !important;
    animation: pulse 1s infinite !important;
}

@keyframes pulse {
    0%   { box-shadow: 0 0 0 0 rgba(224,48,32,0.6); }
    70%  { box-shadow: 0 0 0 10px rgba(224,48,32,0); }
    100% { box-shadow: 0 0 0 0 rgba(224,48,32,0); }
}

/* ── Labels ── */
label, .label-wrap span { color: #c8a070 !important; font-size: 0.85em !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #1a1008; }
::-webkit-scrollbar-thumb { background: #7a4820; border-radius: 3px; }
"""

with gr.Blocks(title="RoboMunch") as demo:

    # ── Header ──
    with gr.Row(elem_id="header-row"):
        gr.Image(
            value="robomunch_logo.png",
            show_label=False,
            container=False,
            height=80,
            width=80,
            elem_id="logo-img",
        )
        gr.Markdown("**ROBO**\n\n*MUNCH*", elem_id="header-title")

    # ── Main columns ──
    with gr.Row():

        # ── ART STUDIO ──
        with gr.Column(scale=1, elem_classes="panel-col"):
            gr.Markdown("**ART STUDIO**", elem_classes="section-title")

            image_output = gr.Image(
                label="Image Output",
                interactive=False,
                elem_id="image-output",
                height=280,
            )
            prompt_input = gr.Textbox(
                label="Prompt",
                placeholder="Type your prompt here.",
                lines=2,
            )
            paint_btn = gr.Button("  Paint", icon="paint_button.png", variant="primary")
            paint_btn.click(fn=tasks.run_image_gen, inputs=prompt_input, outputs=image_output)

        # ── CHAT STUDIO ──
        with gr.Column(scale=1, elem_classes="panel-col"):
            gr.Markdown("**CHAT STUDIO**", elem_classes="section-title")

            chat_output = gr.Chatbot(
                label="",
                height=320,
                show_label=False,
                avatar_images=("robomunch_logo.png", "robomunch_logo.png"),
                layout="panel",
            )

            with gr.Row():
                # Compact mic widget
                voice_input = gr.Audio(
                    sources=["microphone"],
                    type="filepath",
                    label="",
                    elem_id="voice-input",
                    container=False,
                )
                chat_input = gr.Textbox(
                    label="Message",
                    placeholder="Type your message here.",
                    scale=4,
                )

            send_btn = gr.Button("  Send", icon="send_button.png", variant="primary")

    # ── Actions ──
    
    # Run our JS script the moment the app loads to ask for permissions
    demo.load(js=custom_js)

    # Play 'start' beep AND add a CSS class for the red pulse
    voice_input.start_recording(
        fn=None,
        js="() => { window.playRobotSound(true); document.getElementById('voice-input').classList.add('is-recording'); }"
    )

    # Play 'stop' beep, update text box, AND remove the red pulse
    voice_input.stop_recording(
        fn=None,
        js="() => { window.playRobotSound(false); window.showProcessingText(); document.getElementById('voice-input').classList.remove('is-recording'); }"
    )

    # Wrapper function to transcribe AND instantly reset the mic button
    def process_and_reset_mic(audio_path):
        if not audio_path:
            # If the audio is empty (because we just cleared it), do nothing to the chat box
            return gr.Skip(), None
        
        # 1. Get the transcribed text from Whisper
        transcription = tasks.run_asr(audio_path)
        
        # 2. Return the text to the chatbox, and return None to the mic to reset it!
        return transcription, None

    # Run Whisper in the background, update the text box, and clear the audio
    voice_input.change(
        fn=process_and_reset_mic, 
        inputs=voice_input, 
        outputs=[chat_input, voice_input] # Outputting to the mic resets it
    )

    send_btn.click(
        fn=tasks.run_text_gen,
        inputs=[chat_input, chat_output],
        outputs=[chat_output, chat_input]
    )
    
    chat_input.submit(
        fn=tasks.run_text_gen,
        inputs=[chat_input, chat_output],
        outputs=[chat_output, chat_input]
    )

if __name__ == "__main__":
    demo.queue().launch(css=custom_css)