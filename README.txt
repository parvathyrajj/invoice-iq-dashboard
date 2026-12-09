Invoice IQ — synthetic data proof of concept
Windows: extract all files to a folder. Open that folder, click the Explorer address bar, type cmd and press Enter.
Run: py -m pip install -r requirements.txt
Then: py -m streamlit run app.py
If py is unavailable, install Python 3.12 from python.org or use GitHub + Streamlit Community Cloud.
Cloud: upload app.py, core.py, requirements.txt and all three CSV files to the root of a GitHub repository; deploy app.py on share.streamlit.io.
All data is synthetic. No customer information. Reviewer approval and real-world validation pending.
