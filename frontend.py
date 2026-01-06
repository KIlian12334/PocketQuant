import streamlit as st
import subprocess
import sys
import os

st.title("PocketQuant Backtester Frontend")

st.markdown("Enter your trading strategy prompt in natural language, and see the backtest results!")

user_prompt = st.text_area("Strategy Prompt", value="go long once when rsi goes to normal coming from underbought use a trailing tp and sl at 4%", height=100)

if st.button("Run Backtest"):
    with st.spinner("Running backtest... This may take a few minutes."):
        # Modify the backtester script to use the user_prompt
        # For now, we'll run it as is, but ideally, we'd pass the prompt
        
        # Since the script has user_prompt hardcoded, we can replace it temporarily
        script_path = "backtester_v5.py"
        
        # Read the script
        with open(script_path, 'r') as f:
            content = f.read()
        
        # Replace the user_prompt
        old_prompt = 'user_prompt = ("go long once when rsi goes to normal coming from underbought use a trailing tp and sl at 4%")'
        new_prompt = f'user_prompt = ("{user_prompt}")'
        modified_content = content.replace(old_prompt, new_prompt)
        
        # Write to a temp script
        temp_script = "temp_backtester.py"
        with open(temp_script, 'w') as f:
            f.write(modified_content)
        
        # Run the temp script
        try:
            result = subprocess.run([sys.executable, temp_script], capture_output=True, text=True, cwd=os.getcwd())
            st.code(result.stdout)
            if result.stderr:
                st.error(result.stderr)
        except Exception as e:
            st.error(f"Error running backtest: {e}")
        finally:
            # Clean up
            if os.path.exists(temp_script):
                os.remove(temp_script)
    
    st.success("Backtest completed! Check the output above.")

st.markdown("---")
st.markdown("Note: This is a basic implementation. The backtester fetches real market data and may take time.")
