package app.iqoo.llm

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        Engine.init(applicationContext)
        setContent { AppTheme { App() } }
    }

    override fun onStart() {
        super.onStart()
        Engine.appVisible()
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        Engine.trimMemory(level)
    }
}
